"""Regression cases for interrupted batches, retry classification and corpus integrity."""

import gzip
import io
import json
from unittest.mock import Mock

import httpx
import pytest
from botocore.exceptions import ClientError
from qdrant_client.context_headers import get_context_headers
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from hsr_embedder.config import REQUIRED, Config, Failure
from hsr_embedder.corpus import Corpus, bundle, canonical, digest
from hsr_embedder.encoder import Encoder, batches, lexical, validate
from hsr_embedder.gateway import Gateway, Rejected, Staging
from hsr_embedder.retry import Temporary, retry, retry_after

from .synthetic import CountingEncoder, MemoryCorpus, page


@pytest.fixture
def cfg():
    return Config("", "", "", "", "https://example.test", "fake", attempts=3)


def test_config_fails_before_download():
    env = dict.fromkeys(REQUIRED, "sample")
    env.update(
        DB_URL="postgresql://example.test/db",
        AWS_ENDPOINT="https://bucket.test",
        QUADRANT_URL="https://quadrant.test",
        EMBED_DEVICE="cpu",
    )
    assert Config.load(env).slots == ("hsr_blue", "hsr_green")
    for key, value in [
        ("DB_URL", ""),
        ("QUADRANT_URL", "http://example.test"),
        ("EMBED_DEVICE", "auto"),
        ("INDEX_ALIAS", "../alias"),
        ("POINT_BATCH_SIZE", "257"),
    ]:
        with pytest.raises(Failure, match=key):
            Config.load({**env, key: value})


def test_invalid_manifest_or_chunk_is_never_indexed(cfg):
    source = MemoryCorpus(cfg)
    entry, raw = page(1, ["Example"])
    publication = source.publish((entry, raw))
    assert source.publication(publication)[1] == entry
    with pytest.raises(Failure, match="logical digest"):
        source.publication({**publication, "contents_sha256": "0" * 64})
    with pytest.raises(Failure, match="ordering"):
        source.publication(source.publish((entry, raw), (entry, raw)))
    with pytest.raises(Failure, match="checksum"):
        bundle(raw[:-1], entry)
    doc = json.loads(gzip.decompress(raw))
    doc["chunks"][0]["embedding_text"] += "tamper"
    changed = gzip.compress(canonical(doc))
    entry["bundle"].update(size=len(changed), sha256=digest(changed))
    with pytest.raises(Failure, match="chunk identity"):
        bundle(changed, entry)


def test_rate_limit_and_bucket_retries(cfg, monkeypatch):
    sleeps = []
    monkeypatch.setattr("hsr_embedder.retry.time.sleep", sleeps.append)
    op = Mock(side_effect=[Temporary("throttle", 12), "ok"])
    assert retry("test", op, 2) == "ok" and sleeps == [12]
    assert retry_after("invalid") == 0
    source = object.__new__(Corpus)
    source.cfg = cfg
    source.client = Mock()
    source.limiter = Mock()

    def error(code, reason):
        return ClientError(
            {
                "ResponseMetadata": {"HTTPStatusCode": code, "HTTPHeaders": {"retry-after": "13"}},
                "Error": {"Code": reason},
            },
            "GetObject",
        )

    source.client.get_object.side_effect = [
        error(503, "SlowDown"),
        {"Body": io.BytesIO(b"short")},
        {"Body": io.BytesIO(b"object")},
    ]
    assert source.read("key", 6) == b"object"
    source.limiter.pause.assert_any_call(13)
    source.client.get_object.side_effect = error(403, "AccessDenied")
    with pytest.raises(Failure, match="403"):
        source.read("key", 6)
    assert source.client.get_object.call_count == 4


def test_lost_sdk_write_response_and_header_scope(cfg, monkeypatch):
    monkeypatch.setattr("hsr_embedder.retry.time.sleep", lambda _: None)
    gateway = object.__new__(Gateway)
    gateway.cfg = cfg
    gateway.client = Mock()
    calls = []

    def lost(*args, **kwargs):
        calls.append(get_context_headers())
        if len(calls) == 1:
            raise ResponseHandlingException(httpx.ReadTimeout("response lost"))
        raise UnexpectedResponse(409, "version changed", b"", httpx.Headers())

    gateway.client.delete.side_effect = lost
    gateway.checkpoint = lambda _: {
        "version": "id:2",
        "aliases": [],
        "last_write_id": calls[0]["X-Quadrant-Write-Id"],
    }
    stage = Staging(gateway, "blue", "id:1", lambda: None)
    stage.write("delete", [1])
    assert stage.version == "id:2" and len(calls) == 2 and calls[0] == calls[1]
    assert "X-Quadrant-Staging" not in get_context_headers()
    gateway.checkpoint = lambda _: {"version": "id:3", "aliases": ["hsr"], "last_write_id": "unrelated"}
    with pytest.raises(Failure, match="Staging changed"):
        stage.write("delete", [1])
    assert stage.version == "id:2"


def test_sdk_errors_and_batch_splitting(cfg, monkeypatch):
    monkeypatch.setattr("hsr_embedder.retry.time.sleep", lambda _: None)
    api = object.__new__(Gateway)
    api.cfg = cfg
    op = Mock(side_effect=[UnexpectedResponse(503, "busy", b"", httpx.Headers()), 123])
    assert api.read(op) == 123
    with pytest.raises(Rejected, match="401"):
        api.read(Mock(side_effect=UnexpectedResponse(401, "no", b"", httpx.Headers())))
    stage = Staging(api, "blue", "id:1", lambda: None)
    accepted = []

    def send(op, data):
        if len(data["ids"]) > 1:
            raise Rejected(413)
        accepted.extend(data["ids"])

    monkeypatch.setattr(stage, "_send", send)
    stage.write("copy", [11, 12, 13], source="green", source_version="id:2")
    assert accepted == [11, 12, 13]


def test_encoder_length_and_vector_integrity():
    assert list(batches([10, 4, 3, 5], 3, 12)) == [[2, 1], [3], [0]]
    with pytest.raises(Failure, match="limit"):
        list(batches([8193], 8, 8192))
    assert lexical([0, 7, 4, 7, 2], [1, 0.1, 0.7, 0.4, 1], {0, 2}) == {
        "indices": [4, 7],
        "values": [0.7, 0.4],
    }
    vector = CountingEncoder().encode(["x"])[0]
    vector["dense"][0] = float("nan")
    with pytest.raises(Failure, match="normalized"):
        validate(vector)


def test_oom_split_preserves_positions(cfg, monkeypatch):
    import torch

    encoder = Encoder(cfg)

    def forward(ids):
        if len(ids) > 1:
            raise torch.cuda.OutOfMemoryError()
        vector = CountingEncoder().encode(["x"])[0]
        vector["sparse"]["indices"] = ids[0]
        return [vector]

    monkeypatch.setattr(encoder, "_forward", forward)
    result = [{}, {}, {}]
    encoder._encode_batch([[1], [2], [3]], [2, 0, 1], result)
    assert [v["sparse"]["indices"][0] for v in result] == [1, 2, 3]
