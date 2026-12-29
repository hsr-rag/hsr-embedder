"""Read the scraper's immutable manifests and gzip page bundles over S3."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import zlib
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import UUID, uuid5

import boto3
from botocore.config import Config as S3Config
from botocore.exceptions import (
    ClientError,
    HTTPClientError,
    IncompleteReadError,
)
from botocore.exceptions import (
    ConnectionError as StorageConnectionError,
)

from .config import Config, Failure
from .retry import TRANSIENT, Limiter, Temporary, retry, retry_after

PARSER = "hsr-chunker/0.7"
BUNDLE = "hsr-page-bundle/1"
PROFILE = f"{PARSER}/1600/{BUNDLE}"
MANIFEST = "hsr-corpus-manifest/1"
NAMESPACE = UUID("3f664156-80b6-4cd5-9509-b10d95cf53e8")
WIKI = "honkai-star-rail.fandom.com"
HEX = re.compile("[0-9a-f]{64}")
MIB = 1024**2
RECORDS = ("blocks", "chunks", "assets")
LANES = {"lore", "gameplay", "reference"}
STATES = {"ok", "redirect", "disambiguation", "excluded", "empty"}


def canonical(value: object) -> bytes:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return (text + "\n").encode()


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def record_id(*parts) -> str:
    return str(uuid5(NAMESPACE, json.dumps(parts, ensure_ascii=False, separators=(",", ":"))))


def require(condition, reason: str) -> None:
    if not condition:
        raise Failure(f"Invalid published corpus ({reason}).")


def positive(value) -> bool:
    return type(value) is int and value > 0


def check_file(raw: bytes, size: int, sha256: str):
    require(len(raw) == size and digest(raw) == sha256, "object size or checksum")


def manifest(raw: bytes, publication: dict) -> dict[int, dict]:
    check_file(raw, publication["manifest_size"], publication["manifest_sha256"])
    data = json.loads(raw)
    require(
        data["schema"] == MANIFEST
        and data["bundle_schema"] == BUNDLE
        and data["parser_schema"] == PARSER
        and data["profile"] == PROFILE
        and data["max_chars"] == 1600,
        "manifest schema or chunker profile",
    )
    contents = data.pop("contents_sha256")
    data.pop("raw_checkpoint")
    require(contents == publication["contents_sha256"] == digest(canonical(data)), "logical digest")
    pages = {}
    counts = Counter(dict.fromkeys(RECORDS, 0))
    lanes, kinds, states = Counter(), Counter(), Counter()
    previous = 0
    for entry in data["pages"]:
        pid = entry["page_id"]
        require(
            positive(pid) and pid > previous and positive(entry["revision_id"]), "page ordering or ID"
        )
        previous = pid
        identity = entry["input_sha256"]
        obj = entry["bundle"]
        require(
            HEX.fullmatch(identity)
            and obj["key"] == f"parsed/pages/{pid}/{identity}.json.gz"
            and positive(obj["size"])
            and obj["size"] <= 32 * MIB
            and HEX.fullmatch(obj["sha256"]),
            "bundle descriptor",
        )
        require(str(UUID(entry["snapshot_id"])) == entry["snapshot_id"], "snapshot ID")
        totals = entry["counts"]
        require(
            set(totals) == set(RECORDS)
            and all(type(n) is int and n >= 0 for n in totals.values())
            and all(
                positive(n) for n in (*entry["chunk_lanes"].values(), *entry["asset_kinds"].values())
            )
            and entry["status"] in STATES
            and set(entry["chunk_lanes"]) <= LANES
            and sum(entry["chunk_lanes"].values()) == totals["chunks"]
            and sum(entry["asset_kinds"].values()) == totals["assets"],
            "per-page counts",
        )
        counts.update(totals)
        lanes.update(entry["chunk_lanes"])
        kinds.update(entry["asset_kinds"])
        states[entry["status"]] += 1
        pages[pid] = entry
    require(
        pages
        and counts["chunks"] > 0
        and data["counts"] == dict(counts, pages=len(pages))
        and data["chunk_lanes"] == dict(lanes)
        and data["asset_kinds"] == dict(kinds)
        and data["page_status"] == dict(states),
        "empty publication or inconsistent totals",
    )
    return pages


def check_page(doc: dict, entry: dict) -> None:
    page = doc["page"]
    source = page["source"]
    snapshot = entry["snapshot_id"]
    require(
        doc["schema"] == BUNDLE
        and doc["parser_schema"] == PARSER
        and doc["profile"] == PROFILE
        and doc["input_sha256"]
        == entry["input_sha256"]
        == digest(canonical({"source": source, "profile": PROFILE}))
        and all(source[k] == entry[k] for k in ("page_id", "revision_id", "title"))
        and all(page[k] == entry[k] for k in ("snapshot_id", "entity_title", "status", "page_type"))
        and HEX.fullmatch(page["html_sha256"])
        and source["html_sha256"] in (None, page["html_sha256"]),
        "bundle identity",
    )
    url = urlsplit(source["url"])
    require(url.scheme == "https" and url.netloc == WIKI and url.path.startswith("/wiki/"), "wiki URL")
    query = [(k, v) for k, v in parse_qsl(url.query) if k != "oldid"]
    canonical_url = urlunsplit((url.scheme, url.netloc, url.path, urlencode(query), ""))
    require(
        snapshot
        == record_id(
            WIKI,
            entry["page_id"],
            entry["revision_id"],
            page["html_sha256"],
            PARSER,
            entry["title"],
            canonical_url,
            source["namespace"],
            bool(source["is_redirect"]),
        ),
        "snapshot identity",
    )
    require(
        {k: len(doc[k]) for k in RECORDS} == entry["counts"]
        and dict(Counter(c["lane"] for c in doc["chunks"])) == entry["chunk_lanes"]
        and dict(Counter(a["kind"] for a in doc["assets"])) == entry["asset_kinds"]
        and len(page["warnings"]) == entry["warning_count"],
        "bundle record counts",
    )
    blocks = {b["id"] for b in doc["blocks"] if b["snapshot_id"] == snapshot}
    assets = {
        a["ref_id"] for a in doc["assets"] if a["snapshot_id"] == snapshot and a["block_id"] in blocks
    }
    chunks = {c["id"] for c in doc["chunks"]}
    require(
        all(
            len(ids) == len(doc[name])
            for name, ids in (("blocks", blocks), ("assets", assets), ("chunks", chunks))
        ),
        "duplicate or mismatched records",
    )
    for ordinal, chunk in enumerate(doc["chunks"]):
        text = chunk["embedding_text"]
        fingerprint = digest(text.encode())
        require(
            0 < len(text) <= 1600
            and chunk["ordinal"] == ordinal
            and chunk["content_fingerprint"] == fingerprint
            and all(
                chunk[k] == entry[k]
                for k in ("page_id", "revision_id", "snapshot_id", "page_type", "entity_title")
            )
            and chunk["source_title"] == entry["title"]
            and chunk["block_ids"]
            and len(chunk["block_ids"]) == len(chunk["block_spans"])
            and set(chunk["block_ids"]) <= blocks
            and set(chunk["asset_ref_ids"]) <= assets
            and all(chunk[k] is None or chunk[k] in chunks for k in ("prev_id", "next_id"))
            and chunk["id"]
            == record_id(
                snapshot, "chunk", 1600, chunk["block_ids"], chunk["block_spans"], fingerprint
            ),
            "chunk identity or references",
        )


def bundle(raw: bytes, entry: dict) -> dict:
    obj = entry["bundle"]
    check_file(raw, obj["size"], obj["sha256"])
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
            decoded = stream.read(128 * MIB + 1)
        require(len(decoded) <= 128 * MIB, "expanded bundle size")
        doc = json.loads(decoded)
        check_page(doc, entry)
        return doc
    except (EOFError, OSError, zlib.error, KeyError, TypeError, ValueError, AttributeError):
        raise Failure("Invalid page bundle format.") from None


class Corpus:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.limiter = Limiter(cfg.requests_per_second)
        self.client = boto3.session.Session().client(
            "s3",
            endpoint_url=cfg.endpoint,
            region_name=cfg.region,
            aws_access_key_id=cfg.access_key,
            aws_secret_access_key=cfg.secret_key,
            config=S3Config(
                signature_version="s3v4",
                s3={"addressing_style": "path", "payload_signing_enabled": True},
                connect_timeout=10,
                read_timeout=60,
                max_pool_connections=max(10, cfg.workers),
                retries={"total_max_attempts": 1},
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
            ),
        )

    def close(self):
        self.client.close()

    def _request(self, operation: Callable):
        def attempt():
            try:
                return operation()
            except ClientError as exc:
                meta = exc.response["ResponseMetadata"]
                status = meta["HTTPStatusCode"]
                if status in TRANSIENT or exc.response["Error"]["Code"] in {
                    "SlowDown",
                    "RequestTimeout",
                }:
                    delay = retry_after(meta.get("HTTPHeaders", {}).get("retry-after"))
                    raise Temporary(f"HTTP {status}", delay) from None
                raise Failure(f"Bucket rejected a read (HTTP {status}).") from None
            except (HTTPClientError, StorageConnectionError, IncompleteReadError, OSError):
                raise Temporary("connection") from None

        return retry("HF bucket", attempt, self.cfg.attempts, self.limiter)

    def check_access(self):
        self._request(lambda: self.client.head_bucket(Bucket=self.cfg.bucket))

    def read(self, key: str, size: int) -> bytes:
        def get():
            response = self.client.get_object(Bucket=self.cfg.bucket, Key=key)
            with closing(response["Body"]) as body:
                data = body.read(size + 1)
            if len(data) < size:
                raise Temporary("short read")
            return data

        return self._request(get)

    def publication(self, source: dict) -> dict[int, dict]:
        sha = source["manifest_sha256"]
        size = source["manifest_size"]
        require(
            HEX.fullmatch(sha)
            and source["manifest_key"] == f"parsed/manifests/{sha}.json"
            and positive(size)
            and size <= 64 * MIB,
            "manifest descriptor",
        )
        try:
            return manifest(self.read(source["manifest_key"], size), source)
        except (KeyError, TypeError, ValueError, AttributeError):
            raise Failure("Invalid manifest format.") from None

    def page(self, entry: dict) -> dict:
        obj = entry["bundle"]
        try:
            return bundle(self.read(obj["key"], obj["size"]), entry)
        except Failure as exc:
            raise Failure(f"Page {entry['page_id']} failed. {exc}") from None


def prefetch(
    jobs: Iterable[list[int]],
    entries: dict[int, dict],
    needs_download: Callable[[int], bool],
    corpus: Corpus,
    guard: Callable[[], None],
) -> Iterator[tuple[list[int], dict[int, dict]]]:
    """Bound downloads to two page groups and overlap I/O with inference and writes."""
    pool = ThreadPoolExecutor(max_workers=corpus.cfg.workers, thread_name_prefix="hf")
    waiting = deque()
    try:
        for group in jobs:
            guard()
            pending = {
                pid: pool.submit(corpus.page, entries[pid]) for pid in group if needs_download(pid)
            }
            waiting.append((group, pending))
            if len(waiting) >= 2:
                ids, futures = waiting.popleft()
                yield ids, {pid: task.result() for pid, task in futures.items()}
        for ids, futures in waiting:
            yield ids, {pid: task.result() for pid, task in futures.items()}
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
