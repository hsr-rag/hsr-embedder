"""Point identity, compact per-page inventories, and verification of stored payloads."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from struct import Struct
from uuid import UUID

from .config import Failure
from .corpus import canonical
from .database import Page

RECORD = Struct("!16s32s32s")
FIELDS = (
    "page_id",
    "snapshot_id",
    "revision_id",
    "source_title",
    "entity_title",
    "page_type",
    "kind",
    "lane",
    "language",
    "evidence",
    "sections",
    "tabs",
    "context",
    "ordinal",
    "text",
    "embedding_text",
    "content_fingerprint",
    "revision_url",
    "source_url",
    "prev_id",
    "next_id",
    "block_ids",
    "asset_ref_ids",
    "source_anchors",
)


def payload(chunk: dict, entry: dict) -> dict:
    return {**{field: chunk[field] for field in FIELDS}, "bundle": entry["bundle"]}


@dataclass(frozen=True, slots=True)
class Record:
    id: str
    fingerprint: str
    checksum: bytes

    @classmethod
    def from_point(cls, point: dict) -> Record:
        data = point["payload"]
        return cls(point["id"], data["content_fingerprint"], hashlib.sha256(canonical(data)).digest())

    def pack(self) -> bytes:
        return RECORD.pack(UUID(self.id).bytes, bytes.fromhex(self.fingerprint), self.checksum)


def unpack(blob: bytes) -> Iterator[Record]:
    for pid, fingerprint, checksum in RECORD.iter_unpack(blob):
        yield Record(str(UUID(bytes=pid)), fingerprint.hex(), checksum)


def verify_points(points, wanted: dict[str, Record]):
    remaining = set(wanted)
    for point in points:
        key = point["id"]
        if key not in remaining or wanted[key] != Record.from_point(point):
            raise Failure("Point ID, fingerprint or payload verification failed.")
        remaining.remove(key)
    if remaining:
        raise Failure(f"Missing {len(remaining)} expected points.")


def page_groups(
    ids: list[int], desired: dict[int, Page], before: dict[int, Page]
) -> Iterator[list[int]]:
    group = []
    size = 0
    for pid in ids:
        count = max((pages[pid].count for pages in (desired, before) if pid in pages), default=0)
        if group and (len(group) >= 48 or size + count > 512):
            yield group
            group = []
            size = 0
        size += count
        group.append(pid)
    if group:
        yield group
