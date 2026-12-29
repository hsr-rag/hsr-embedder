"""Converge an inactive collection to one pinned manifest, one verified group at a time."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import chain

from .config import Failure
from .corpus import Corpus, prefetch
from .database import Database, Page, Slot
from .encoder import Encoder, validate
from .gateway import Staging, chunks
from .inventory import Record, page_groups, payload, unpack, verify_points

LOG = logging.getLogger("hsr")


class Indexer:
    def __init__(
        self,
        db: Database,
        staging: Staging,
        active: Slot | None,
        corpus: Corpus,
        encoder: Encoder,
        guard: Callable[[], None],
    ):
        self.db = db
        self.stage = staging
        self.api = staging.api
        self.active = active
        self.corpus = corpus
        self.encoder = encoder
        self.guard = guard
        self.counters = Counter()

    def build(self, entries: dict, dirty: list[int]):
        desired = {pid: Page.from_entry(e) for pid, e in entries.items()}
        before = self.db.pages(self.stage.name)
        serving = self.db.pages(self.active.name) if self.active else {}
        changes = sorted(
            pid
            for pid in (before.keys() | desired.keys()) - set(dirty)
            if before.get(pid) != desired.get(pid)
        )
        self.counters["skipped_pages"] = len(desired) - len(set(desired) & (set(changes) | set(dirty)))
        self.counters["removed_pages"] = len(before.keys() - desired.keys())
        copyable = {pid for pid in desired if serving.get(pid) == desired[pid]}
        jobs = chain([dirty] if dirty else [], page_groups(changes, desired, before))
        work = prefetch(
            jobs, entries, lambda pid: pid in desired and pid not in copyable, self.corpus, self.guard
        )
        with closing(work), ThreadPoolExecutor(max_workers=1, thread_name_prefix="quadrant") as writer:
            for index, (ids, documents) in enumerate(work):
                self.guard()
                self._apply(ids, entries, documents, writer, recovering=bool(dirty and index == 0))
                self.counters["completed_pages"] += len(ids)
                if index % 10 == 0:
                    LOG.info("Staging %s %s", self.stage.name, dict(self.counters))
        if self.db.pages(self.stage.name) != desired:
            raise Failure("Staging inventory differs from the pinned publication.")
        LOG.info("Verified page inventory %s", dict(self.counters))

    def _apply(
        self,
        ids: list[int],
        entries: dict,
        documents: dict,
        writer: ThreadPoolExecutor,
        *,
        recovering: bool,
    ):
        name = self.stage.name
        source = self.active.name if self.active else None
        previous = self.db.records(name, ids)
        live = self.db.records(source, ids)
        if recovering:
            existing = {p["id"]: Record.from_point(p) for p in self.api.scroll(name, ids)}
        else:
            existing = {r.id: r for blob in previous.values() for r in unpack(blob)}
        live_records = {r.id: r for blob in live.values() for r in unpack(blob)}
        records: dict[int, bytes] = {}
        wanted: dict[str, Record] = {}
        payloads = {}
        for pid in ids:
            if pid not in entries:
                continue
            if pid in documents:
                packed = bytearray()
                for chunk in documents[pid]["chunks"]:
                    key = chunk["id"]
                    payloads[key] = payload(chunk, entries[pid])
                    record = Record.from_point({"id": key, "payload": payloads[key]})
                    packed.extend(record.pack())
                records[pid] = bytes(packed)
            else:
                records[pid] = live[pid]
            for record in unpack(records[pid]):
                if record.id in wanted:
                    raise Failure("Duplicate chunk IDs in the page group.")
                wanted[record.id] = record

        copy, encode = [], []
        for key, record in wanted.items():
            if existing.get(key) == record:
                self.counters["present"] += 1
            elif live_records.get(key) == record:
                copy.append(key)
            else:
                encode.append(key)
        obsolete = sorted(existing.keys() - wanted.keys())
        if not recovering:
            self.db.mark_dirty(name, ids)
        if copy:
            self.stage.write("copy", copy, source=source, source_version=self.active.version)
            self.counters["copied"] += len(copy)
        if encode:
            cache = {}
            for collection, inventory in ((source, live_records), (name, existing)):
                for record in inventory.values():
                    cache[record.fingerprint] = (collection, record.id)
            # One request may overlap the next encode. Keep version changes serialized
            # and observe all acknowledgements before deletion or checkpointing.
            pending = None
            for batch in self._points(encode, payloads, cache):
                if pending is not None:
                    pending.result()
                pending = writer.submit(self.stage.write, "upsert", batch)
            if pending is not None:
                pending.result()
        if obsolete:
            self.stage.write("delete", obsolete)
            self.counters["deleted"] += len(obsolete)
        if wanted or obsolete:
            # One filtered read catches orphan IDs as well as missing or stale payloads.
            verify_points(self.api.scroll(name, ids), wanted)
        self.db.save(name, self.stage.version, ids, entries, records)

    def _points(self, keys: list[str], payloads: dict, cache: dict) -> Iterator[list[dict]]:
        by_text = {}
        for key in keys:
            data = payloads[key]
            by_text.setdefault(data["content_fingerprint"], []).append(key)
        for group in chunks(list(by_text), self.api.cfg.point_batch):
            self.guard()
            vectors = {}
            for name in {cache[fp][0] for fp in group if fp in cache}:
                requested = [cache[fp][1] for fp in group if fp in cache and cache[fp][0] == name]
                for point in self.api.retrieve(name, requested, vectors=True):
                    fp = point["payload"]["content_fingerprint"]
                    if cache.get(fp) != (name, point["id"]):
                        raise Failure("Vector reuse identity changed.")
                    vectors[fp] = validate(point["vector"])
            misses = [fp for fp in group if fp not in vectors]
            if misses:
                texts = [payloads[by_text[fp][0]]["embedding_text"] for fp in misses]
                vectors.update(zip(misses, self.encoder.encode(texts), strict=True))
            self.counters["encoded"] += len(misses)
            self.counters["reused"] += sum(len(by_text[fp]) for fp in group) - len(misses)
            yield [
                {"id": key, "payload": payloads[key], "vector": validate(vectors[fp])}
                for fp in group
                for key in by_text[fp]
            ]
