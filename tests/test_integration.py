"""Use Quadrant's loopback PostgreSQL and Qdrant harness. No external credentials."""

import importlib.util
import os
import secrets
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import psycopg
import pytest

from hsr_embedder.config import Config, Failure, Paused
from hsr_embedder.database import Database, connect, migrate
from hsr_embedder.gateway import Gateway, Staging
from hsr_embedder.pipeline import Pipeline

from .synthetic import CountingEncoder, MemoryCorpus, page

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    if not os.getenv("QDB_SOURCE"):
        pytest.skip("Set QDB_SOURCE to a Quadrant checkout with its local test dependencies.")
    root = Path(os.environ["QDB_SOURCE"]).resolve()
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("qdb_harness", root / "tests" / "conftest.py")
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    from quadrant.api import create_app
    from quadrant.config import Config as ServerConfig
    from quadrant.contracts import Key, Project

    temp = tmp_path_factory.mktemp("hsr")
    port = harness.free_port()
    with harness.postgres(temp) as url, harness.node(temp / "node", port):
        with patch.dict(os.environ, {"QDB_URL": url}):
            harness.command.upgrade(harness.Alembic(str(root / "alembic.ini")), "head")
        cfg = ServerConfig(
            password=secrets.token_urlsafe(20),
            db_url=url,
            port=port,
            bucket=temp / "bucket",
            scratch=temp / "work",
            local=True,
            node_key="local-test-only",
            min_free_mb=16,
        )
        with pytest.raises(psycopg.errors.UndefinedTable):
            migrate(url)
        with connect(url) as conn:
            conn.execute("CREATE SCHEMA hsr")
            conn.execute("""
                CREATE TABLE hsr.parse_publication (
                    singleton boolean PRIMARY KEY DEFAULT true, manifest_key text, manifest_size bigint,
                    manifest_sha256 text, contents_sha256 text, run_id uuid,
                    published_at timestamptz DEFAULT clock_timestamp()
                )
            """)
        migrate(url)
        migrate(url)
        app = create_app(cfg)
        with harness.serve(app) as base:
            api = app.state.platform
            api.add_project(Project(name="demo"))
            key = api.issue_key(Key(project="demo", name="Test", permission="write"))
            yield url, base, key["secret"]


@pytest.fixture
def job(server):
    url, base, key = server
    cfg = Config(
        url,
        "",
        "",
        "",
        base,
        key,
        device="cpu",
        grace=0,
        point_batch=2,
        alias="test_" + secrets.token_hex(4),
    )
    with closing(Database(url, cfg.alias)) as db, closing(Gateway(cfg)) as api:
        db.transaction(lambda conn: conn.execute("DELETE FROM hsr.parse_publication"))
        yield Pipeline(cfg, db, api, MemoryCorpus(cfg), CountingEncoder())


def publish(job, *pages):
    meta = job.corpus.publish(*pages)
    job.db.transaction(
        lambda c: c.execute(
            """INSERT INTO hsr.parse_publication
           (manifest_key,manifest_size,manifest_sha256,contents_sha256,run_id)
           VALUES (%(manifest_key)s,%(manifest_size)s,%(manifest_sha256)s,%(contents_sha256)s,%(run_id)s)
           ON CONFLICT (singleton) DO UPDATE SET manifest_key=excluded.manifest_key,
           manifest_size=excluded.manifest_size, manifest_sha256=excluded.manifest_sha256,
           contents_sha256=excluded.contents_sha256, run_id=excluded.run_id, published_at=clock_timestamp()""",
            meta,
        )
    )


def test_three_releases_and_rollback(job):
    assert job.sync()["outcome"] == "waiting_for_publication"
    unchanged = page(1, ["Alpha", "Beta"])
    original = page(2, ["Gamma", "Delta"])
    removed = page(3, ["Obsolete"])
    publish(job, unchanged, original, removed, page(4, []))
    assert job.check()["pages"] == job.preview()["added"] == 4
    blue, green = job.cfg.slots
    assert job.sync()["collection"] == blue
    assert job.verify()["points"] == 5
    assert len(job.encoder.inputs) == 5
    job.corpus.reads.clear()
    # A new raw checkpoint with identical logical contents should be free.
    publish(job, unchanged, original, removed, page(4, []))
    version = job.api.checkpoint(blue)["version"]
    assert job.sync()["outcome"] == "unchanged"
    assert job.api.checkpoint(blue)["version"] == version
    assert not job.corpus.reads
    moved = page(2, ["Gamma", "Delta"], title="Moved")
    publish(job, unchanged, moved, page(4, ["New"], rev=2), page(5, []))
    result = job.sync()
    assert result["collection"] == green
    assert result["progress"]["copied"] == 2
    assert result["progress"]["reused"] == 2
    assert result["progress"]["encoded"] == 1
    assert job.verify()["points"] == 5
    assert job.sync(rollback_to=blue)["collection"] == blue
    assert job.sync(rollback_to=blue)["outcome"] == "unchanged"
    assert job.sync(rollback_to=green)["collection"] == green
    publish(job, page(1, [], rev=3), moved, page(4, ["New"], rev=2), page(5, ["More"], rev=2))
    result = job.sync()
    assert result["collection"] == blue and job.verify()["points"] == 4
    assert result["progress"]["deleted"] == 5
    assert len(job.encoder.inputs) == 7
    assert {p["payload"]["page_id"] for p in job.api.scroll(blue)} == {2, 4, 5}
    publish(job, page(1, ["Too small"], rev=4))
    with pytest.raises(Failure, match="20%"):
        job.sync()
    assert job.api.alias() == blue


def test_restart_after_partial_ack_and_promotion(job, monkeypatch):
    first = page(1, ["One", "Two", "Three", "Four"])
    publish(job, first)
    actual_send = Staging._send

    def stop_after_write(self, *args):
        actual_send(self, *args)
        raise Paused("Simulated notebook stop")

    with monkeypatch.context() as scope:
        scope.setattr(Staging, "_send", stop_after_write)
        with pytest.raises(Paused):
            job.sync()
    assert not job.api.alias()
    # The next encode may already have run while the first write was in flight.
    assert job.encoder.inputs[:2] == ["One", "Two"]
    job.encoder.inputs.clear()
    publish(job, page(1, ["A", "B", "C", "D"], rev=2))
    assert job.preview()["resuming"]
    assert job.sync()["progress"]["present"] == 2
    assert job.encoder.inputs == ["Three", "Four"]
    blue, green = job.cfg.slots
    assert job.api.alias() == blue

    def stop(*args, **kwargs):
        raise Paused("Simulated notebook stop")

    with monkeypatch.context() as scope:
        scope.setattr(job.api, "switch", stop)
        with pytest.raises(Paused):
            job.sync()
        assert job.api.alias() == blue
        assert job.status()["pending"] == green
    with monkeypatch.context() as scope:
        scope.setattr(job.db, "finish_switch", stop)
        with pytest.raises(Paused):
            job.sync()
        assert job.api.alias() == green
        assert job.status()["active"] == blue
    assert job.sync()["collection"] == green
    assert job.sync()["outcome"] == "unchanged"
    assert job.encoder.inputs == ["Three", "Four", "A", "B", "C", "D"]


def test_resume_after_complete_group_before_checkpoint(job, monkeypatch):
    publish(job, page(1, ["One", "Two", "Three"]))

    def stop(*args, **kwargs):
        raise Paused("Stopped after writing the complete group")

    with monkeypatch.context() as scope:
        scope.setattr(job.db, "save", stop)
        with pytest.raises(Paused):
            job.sync()
    blue, _ = job.cfg.slots
    assert job.api.count(blue) == 3
    assert job.db.totals(blue)["points"] == 0
    assert job.db.status()[1][blue].dirty_pages == [1]
    job.encoder.inputs.clear()
    result = job.sync()
    assert result["outcome"] == "published"
    assert result["progress"]["present"] == 3
    assert not job.encoder.inputs
    assert job.verify()["points"] == 3


def test_concurrent_writer_and_fencing(job):
    with closing(Database(job.cfg.db_url, job.cfg.alias)) as other:
        with other.lease() as acquired:
            assert acquired
            assert job.sync()["outcome"] == "already_running"
            other.transaction(
                lambda c: c.execute(
                    "UPDATE hsr_embedding.indexes SET expires_at=clock_timestamp() WHERE alias=%s",
                    (job.cfg.alias,),
                )
            )
            with job.db.lease() as recovered:
                assert recovered
                with pytest.raises(Failure, match="expired"):
                    other.mark_dirty(job.cfg.slots[0], [1])
