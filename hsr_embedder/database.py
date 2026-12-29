"""Independent scraper reader, fenced writer lease and per-collection checkpoints."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from importlib.resources import files
from urllib.parse import urlsplit
from uuid import uuid4

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .config import Failure
from .encoder import PROFILE
from .retry import Temporary, retry

LOG = logging.getLogger("hsr")
VERSION = 1
LEASE_SECONDS = 180
HEARTBEAT = 30
PUBLICATION = """
    SELECT manifest_key, manifest_size, manifest_sha256, contents_sha256,
           run_id::text, published_at::text
    FROM hsr.parse_publication WHERE singleton
"""


class TimedConnection(psycopg.Connection):
    """Bound a stalled network read even if PostgreSQL has completed the query."""

    def wait(self, gen, interval=0.1, timeout=None):
        try:
            return super().wait(gen, interval=interval, timeout=45 if timeout is None else timeout)
        except psycopg.OperationalError as exc:
            if not exc.sqlstate:
                self.close()
            raise


def connect(url: str):
    local = urlsplit(url).hostname in ("localhost", "127.0.0.1", "::1")
    options = psycopg.conninfo.conninfo_to_dict(url)
    if not local and options.get("sslmode") not in {"require", "verify-ca", "verify-full"}:
        options["sslmode"] = "require"
    options.update(
        connect_timeout=10,
        application_name="hsr_embedder",
        keepalives=1,
        keepalives_idle=30,
        keepalives_interval=10,
        keepalives_count=3,
    )
    return TimedConnection.connect(
        autocommit=True, row_factory=dict_row, prepare_threshold=None, **options
    )


def check_schema(conn):
    if conn.execute("SELECT to_regclass('hsr_embedding.schema_version') AS v").fetchone()["v"] is None:
        raise Failure("Run python -m hsr_embedder db upgrade once on the scraper database.")
    row = conn.execute("SELECT version FROM hsr_embedding.schema_version WHERE singleton").fetchone()
    if not row or row["version"] != VERSION:
        raise Failure("Unexpected hsr_embedding schema version.")


def migrate(url: str):
    with connect(url) as conn, conn.transaction():
        conn.execute("SET LOCAL lock_timeout = '10s'")
        conn.execute("SELECT pg_advisory_xact_lock(487120037401)")
        # Check the consumer is pointed at the intended database before creating anything.
        conn.execute(PUBLICATION).fetchone()
        if not conn.execute(
            "SELECT to_regnamespace('hsr_embedding') IS NOT NULL AS present"
        ).fetchone()["present"]:
            script = (
                files("hsr_embedder").joinpath("migrations", "001_inventory.sql").read_text("utf-8")
            )
            conn.execute(script)
        check_schema(conn)


@dataclass(frozen=True)
class Page:
    identity: str
    checksum: str
    count: int

    @classmethod
    def from_entry(cls, entry: dict) -> Page:
        return cls(entry["input_sha256"], entry["bundle"]["sha256"], entry["counts"]["chunks"])


@dataclass(frozen=True)
class Slot:
    name: str
    version: str
    profile: str
    publication: dict
    verified: bool
    dirty_pages: list[int]
    retired_seconds: float | None


class Database:
    """Short transactions only. The heartbeat uses its own connection."""

    def __init__(self, url: str, alias: str, attempts: int = 4):
        self.url = url
        self.alias = alias
        self.attempts = attempts
        self.conn = None
        self.owner = uuid4()
        self.generation = None
        self.lost = threading.Event()
        self.valid_until = 0.0

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def transaction(self, action: Callable, *, fenced=False):
        def execute():
            try:
                if self.conn is None or self.conn.closed:
                    self.conn = connect(self.url)
                with self.conn.transaction():
                    self.conn.execute("SET LOCAL statement_timeout = '30s'")
                    if fenced:
                        self.guard()
                        row = self.conn.execute(
                            """SELECT 1 FROM hsr_embedding.indexes
                               WHERE alias=%s AND owner=%s AND generation=%s
                               AND expires_at > clock_timestamp() FOR UPDATE""",
                            (self.alias, self.owner, self.generation),
                        ).fetchone()
                        if not row:
                            raise Failure("The writer lease expired.")
                    return action(self.conn)
            except (psycopg.OperationalError, psycopg.InterfaceError) as exc:
                self.close()
                if exc.sqlstate and not exc.sqlstate.startswith(("08", "40", "53", "55", "57")):
                    raise Failure("PostgreSQL rejected the connection or transaction.") from None
                raise Temporary("connection or busy database") from None

        return retry("PostgreSQL", execute, self.attempts)

    def publication(self):
        return self.transaction(lambda c: c.execute(PUBLICATION).fetchone())

    def status(self):
        def read(conn):
            check_schema(conn)
            row = conn.execute(
                """SELECT active, pending, coalesce(expires_at > clock_timestamp(),false) AS busy
                   FROM hsr_embedding.indexes WHERE alias=%s""",
                (self.alias,),
            ).fetchone()
            rows = conn.execute(
                """SELECT name, version, profile, publication, verified, dirty_pages,
                          extract(epoch FROM clock_timestamp()-retired_at)::float AS retired_seconds
                   FROM hsr_embedding.collections WHERE alias=%s""",
                (self.alias,),
            ).fetchall()
            return row or {"active": None, "pending": None, "busy": False}, {
                r["name"]: Slot(**r) for r in rows
            }

        return self.transaction(read)

    def guard(self):
        if self.generation is None or self.lost.is_set() or time.monotonic() >= self.valid_until:
            raise Failure("Writer lease lost. Resume with a new run.")

    def _acquire(self, conn):
        check_schema(conn)
        row = conn.execute(
            """INSERT INTO hsr_embedding.indexes AS i(alias,owner,generation,expires_at)
               VALUES (%s,%s,1,clock_timestamp()+make_interval(secs => %s))
               ON CONFLICT (alias) DO UPDATE SET owner=excluded.owner,
                   generation=i.generation+1, expires_at=excluded.expires_at
               WHERE i.owner IS NULL OR i.owner=excluded.owner OR i.expires_at<=clock_timestamp()
               RETURNING generation""",
            (self.alias, self.owner, LEASE_SECONDS),
        ).fetchone()
        return row["generation"] if row else None

    def _renew(self, conn):
        return conn.execute(
            """UPDATE hsr_embedding.indexes SET expires_at=clock_timestamp()+make_interval(secs => %s)
               WHERE alias=%s AND owner=%s AND generation=%s AND expires_at>clock_timestamp()
               RETURNING generation""",
            (LEASE_SECONDS, self.alias, self.owner, self.generation),
        ).fetchone()

    def _heartbeat(self, stop: threading.Event):
        db = Database(self.url, self.alias, attempts=3)
        try:
            while not stop.wait(HEARTBEAT):
                before = time.monotonic()
                if not db.transaction(self._renew):
                    self.lost.set()
                    return
                self.valid_until = before + LEASE_SECONDS - 10
        except Exception:
            self.lost.set()
            LOG.error("PostgreSQL lease renewal failed.")
        finally:
            db.close()

    @contextmanager
    def lease(self) -> Iterator[bool]:
        self.lost.clear()
        before = time.monotonic()
        self.generation = self.transaction(self._acquire)
        if self.generation is None:
            yield False
            return
        self.valid_until = before + LEASE_SECONDS - 10
        stop = threading.Event()
        worker = threading.Thread(target=self._heartbeat, args=(stop,), name="lease", daemon=True)
        worker.start()
        try:
            yield True
        finally:
            stop.set()
            worker.join(timeout=10)
            with suppress(psycopg.Error, Failure):
                self.transaction(
                    lambda conn: conn.execute(
                        """UPDATE hsr_embedding.indexes SET owner=NULL, expires_at=NULL
                       WHERE alias=%s AND owner=%s AND generation=%s""",
                        (self.alias, self.owner, self.generation),
                    )
                )
            self.generation = None

    def pages(self, name: str | None) -> dict[int, Page]:
        if not name:
            return {}
        rows = self.transaction(
            lambda c: c.execute(
                """SELECT page_id, entry->>'input_sha256' AS identity, entry->'bundle'->>'sha256' AS checksum,
                      (entry->'counts'->>'chunks')::integer AS count
               FROM hsr_embedding.pages WHERE alias=%s AND collection=%s""",
                (self.alias, name),
            ).fetchall()
        )
        return {r["page_id"]: Page(r["identity"], r["checksum"], r["count"]) for r in rows}

    def totals(self, name: str) -> dict:
        return self.transaction(
            lambda c: c.execute(
                """SELECT count(*) AS pages, coalesce(sum(octet_length(records) / 80),0) AS points
               FROM hsr_embedding.pages WHERE alias=%s AND collection=%s""",
                (self.alias, name),
            ).fetchone()
        )

    def records(self, name: str | None, ids: list[int]) -> dict[int, bytes]:
        if not name or not ids:
            return {}
        rows = self.transaction(
            lambda c: c.execute(
                """SELECT page_id, records FROM hsr_embedding.pages
               WHERE alias=%s AND collection=%s AND page_id=ANY(%s)""",
                (self.alias, name, ids),
                binary=True,
            ).fetchall()
        )
        return {r["page_id"]: r["records"] for r in rows}

    def begin(self, name: str, version: str, publication: dict):
        self.transaction(
            lambda c: c.execute(
                """INSERT INTO hsr_embedding.collections(alias,name,version,profile,publication)
               VALUES (%s,%s,%s,%s,%s)
               ON CONFLICT (alias,name) DO UPDATE SET publication=excluded.publication,
                   verified=false, retired_at=NULL, updated_at=clock_timestamp()""",
                (self.alias, name, version, PROFILE, Jsonb(publication)),
            ),
            fenced=True,
        )

    def mark_dirty(self, name: str, ids: list[int]):
        updated = self.transaction(
            lambda c: c.execute(
                """UPDATE hsr_embedding.collections SET dirty_pages=%s, updated_at=clock_timestamp()
               WHERE alias=%s AND name=%s AND NOT verified
               AND (cardinality(dirty_pages)=0 OR dirty_pages=%s::bigint[]) RETURNING name""",
                (ids, self.alias, name, ids),
            ).fetchone(),
            fenced=True,
        )
        if not updated:
            raise Failure("Another batch is awaiting verification.")

    def save(self, name: str, version: str, ids: list[int], entries: dict, records: dict[int, bytes]):
        def apply(conn):
            # A committed checkpoint can lose its response. Repeating the same save is safe.
            updated = conn.execute(
                """UPDATE hsr_embedding.collections SET version=%s, dirty_pages='{}', updated_at=clock_timestamp()
                   WHERE alias=%s AND name=%s AND NOT verified
                   AND (dirty_pages=%s::bigint[] OR (cardinality(dirty_pages)=0 AND version=%s))
                   RETURNING name""",
                (version, self.alias, name, ids, version),
            ).fetchone()
            if not updated:
                raise Failure("Page group changed during verification.")
            conn.execute(
                """DELETE FROM hsr_embedding.pages WHERE alias=%s AND collection=%s
                   AND page_id=ANY(%s)""",
                (self.alias, name, ids),
            )
            with conn.cursor().copy(
                "COPY hsr_embedding.pages (alias,collection,page_id,entry,records) FROM STDIN"
            ) as copy:
                for pid in ids:
                    if pid in entries:
                        copy.write_row((self.alias, name, pid, Jsonb(entries[pid]), records[pid]))

        self.transaction(apply, fenced=True)

    def prepare_switch(self, name: str, version: str):
        def prepare(conn):
            row = conn.execute(
                """UPDATE hsr_embedding.collections SET verified=true, updated_at=clock_timestamp()
                   WHERE alias=%s AND name=%s AND version=%s AND cardinality(dirty_pages)=0
                   RETURNING name""",
                (self.alias, name, version),
            ).fetchone()
            if not row:
                raise Failure("Inventory changed during verification.")
            conn.execute(
                "UPDATE hsr_embedding.indexes SET pending=%s WHERE alias=%s", (name, self.alias)
            )

        self.transaction(prepare, fenced=True)

    def finish_switch(self, name: str):
        def finish(conn):
            row = conn.execute(
                "SELECT active,pending FROM hsr_embedding.indexes WHERE alias=%s", (self.alias,)
            ).fetchone()
            if row["active"] == name and row["pending"] is None:
                return
            if row["pending"] != name:
                raise Failure("Publication intent changed.")
            conn.execute(
                """UPDATE hsr_embedding.collections
                   SET retired_at=CASE WHEN name=%s THEN NULL ELSE clock_timestamp() END
                   WHERE alias=%s""",
                (name, self.alias),
            )
            conn.execute(
                """UPDATE hsr_embedding.indexes SET active=pending,pending=NULL,switched_at=clock_timestamp()
                   WHERE alias=%s""",
                (self.alias,),
            )

        self.transaction(finish, fenced=True)
