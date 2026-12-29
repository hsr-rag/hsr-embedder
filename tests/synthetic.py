"""Small self-contained corpus with valid page, block and chunk identities."""

import gzip
from collections import Counter
from uuid import uuid4

from hsr_embedder.corpus import (
    BUNDLE,
    MANIFEST,
    PARSER,
    PROFILE,
    WIKI,
    Corpus,
    canonical,
    digest,
    record_id,
)


def page(pid, texts, rev=1, title=None):
    title = title or f"Example{pid}"
    html_hash = digest(canonical([pid, rev, texts]))
    source = {
        "page_id": pid,
        "title": title,
        "revision_id": rev,
        "namespace": 0,
        "is_redirect": not texts,
        "url": f"https://{WIKI}/wiki/{title}",
        "html_sha256": html_hash,
        "html_key": "raw/example",
        "html_size_bytes": 60,
        "revision_timestamp": None,
    }
    snapshot = record_id(WIKI, pid, rev, html_hash, PARSER, title, source["url"], 0, not texts)
    identity = digest(canonical({"source": source, "profile": PROFILE}))
    info = {
        "snapshot_id": snapshot,
        "entity_title": title,
        "page_type": "article",
        "status": "ok" if texts else "redirect",
    }
    doc = {
        "profile": PROFILE,
        "schema": BUNDLE,
        "parser_schema": PARSER,
        "input_sha256": identity,
        "page": {**info, "html_sha256": html_hash, "source": source, "warnings": []},
        "blocks": [],
        "chunks": [],
        "assets": [],
    }
    for i, text in enumerate(texts):
        block = record_id(snapshot, "block", i)
        doc["blocks"].append({"id": block, "snapshot_id": snapshot})
        fp = digest(text.encode())
        spans = [[0, len(text)]]
        doc["chunks"].append(
            {
                "id": record_id(snapshot, "chunk", 1600, [block], spans, fp),
                "embedding_text": text,
                "content_fingerprint": fp,
                "text": text,
                "page_id": pid,
                "revision_id": rev,
                "source_title": title,
                "snapshot_id": snapshot,
                "entity_title": title,
                "page_type": "article",
                "source_url": source["url"],
                "revision_url": source["url"] + f"?oldid={rev}",
                "lane": "lore",
                "language": "en",
                "evidence": "story",
                "kind": "paragraph",
                "prev_id": None,
                "next_id": None,
                "block_ids": [block],
                "block_spans": spans,
                "asset_ref_ids": [],
                "ordinal": i,
                "sections": [],
                "context": [],
                "source_anchors": [],
                "tabs": [],
            }
        )
    blob = gzip.compress(canonical(doc), mtime=0)
    entry = {
        "page_id": pid,
        "revision_id": rev,
        "title": title,
        "input_sha256": identity,
        **info,
        "bundle": {
            "key": f"parsed/pages/{pid}/{identity}.json.gz",
            "size": len(blob),
            "sha256": digest(blob),
        },
        "counts": {"blocks": len(texts), "chunks": len(texts), "assets": 0},
        "chunk_lanes": {"lore": len(texts)} if texts else {},
        "asset_kinds": {},
        "warning_count": 0,
    }
    return entry, blob


class MemoryCorpus(Corpus):
    def __init__(self, cfg):
        self.cfg = cfg
        self.objects = {}
        self.reads = []

    def read(self, key, size):
        self.reads.append(key)
        return self.objects[key]

    def publish(self, *pages):
        entries = [e for e, _ in pages]
        for entry, blob in pages:
            self.objects[entry["bundle"]["key"]] = blob
        n = sum(e["counts"]["chunks"] for e in entries)
        contents = {
            "schema": MANIFEST,
            "bundle_schema": BUNDLE,
            "parser_schema": PARSER,
            "profile": PROFILE,
            "max_chars": 1600,
            "pages": entries,
            "page_status": dict(Counter(e["status"] for e in entries)),
            "counts": {"blocks": n, "chunks": n, "assets": 0, "pages": len(entries)},
            "chunk_lanes": {"lore": n} if n else {},
            "asset_kinds": {},
        }
        sha = digest(canonical(contents))
        raw = canonical({**contents, "raw_checkpoint": str(uuid4()), "contents_sha256": sha})
        key = f"parsed/manifests/{digest(raw)}.json"
        self.objects[key] = raw
        return {
            "manifest_key": key,
            "manifest_size": len(raw),
            "manifest_sha256": digest(raw),
            "contents_sha256": sha,
            "run_id": uuid4(),
        }


class CountingEncoder:
    def __init__(self):
        self.inputs = []

    def encode(self, texts):
        self.inputs.extend(texts)
        return [
            {"dense": [1.0] + [0.0] * 1023, "sparse": {"indices": [7], "values": [0.25]}} for _ in texts
        ]
