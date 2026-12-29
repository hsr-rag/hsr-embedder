"""Publish one complete corpus. Quadrant's alias is the reader's source of truth."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from .config import Config, Failure, Paused
from .corpus import Corpus
from .database import Database, Page, Slot
from .encoder import PROFILE, Encoder
from .gateway import Gateway, Staging, chunks
from .indexing import Indexer
from .inventory import unpack, verify_points

LOG = logging.getLogger("hsr")


@dataclass(frozen=True)
class Plan:
    active: Slot | None
    target: str
    staging: Slot | None
    publication: dict
    entries: dict
    points: int


class Pipeline:
    def __init__(self, cfg: Config, db: Database, api: Gateway, corpus: Corpus, encoder: Encoder):
        self.cfg = cfg
        self.db = db
        self.api = api
        self.corpus = corpus
        self.encoder = encoder
        self.deadline = 0.0

    def guard(self):
        self.db.guard()
        if time.monotonic() >= self.deadline:
            raise Paused("Runtime budget reached. The next sync resumes from PostgreSQL.")

    def check(self) -> dict:
        capabilities = self.api.check()
        self.db.status()
        source = self.db.publication()
        if source:
            pages = self.corpus.publication(source)
            self.corpus.page(next(iter(pages.values())))
        else:
            self.corpus.check_access()
        return {
            "outcome": "connected",
            "device": self.cfg.device,
            "qdrant": capabilities["qdrant_version"],
            "snapshot_seconds": capabilities["snapshot_interval"],
            "pages": len(pages) if source else 0,
        }

    def status(self) -> dict:
        state, slots = self.db.status()
        actual = self.api.alias()
        return {
            **state,
            "alias": self.cfg.alias,
            "serving": actual,
            "collections": {
                name: {
                    "verified": slot.verified,
                    "version": slot.version,
                    "publication": slot.publication["contents_sha256"],
                    "interrupted_pages": len(slot.dirty_pages),
                    **self.db.totals(name),
                }
                for name, slot in slots.items()
            },
        }

    def _verified(self, slot: Slot, *, serving: bool, smoke=False) -> dict:
        if not slot.verified or slot.profile != PROFILE or slot.dirty_pages:
            raise Failure("Expected a complete collection for this index profile.")
        checkpoint = self.api.checkpoint(slot.name)
        if checkpoint["name"] != slot.name or checkpoint["version"] != slot.version:
            raise Failure("Collection version differs from the verified PostgreSQL inventory.")
        expected = [self.cfg.alias] if serving else []
        if checkpoint["aliases"] != expected:
            raise Failure("Collection aliases changed outside this publisher.")
        self.api.schema(slot.name, publishing=smoke)
        totals = self.db.totals(slot.name)
        if totals["points"] != checkpoint["points"] or self.api.count(slot.name) != totals["points"]:
            raise Failure("Point counts disagree with the verified inventory.")
        if smoke:
            self.api.smoke(slot.name)
        return totals

    def verify(self) -> dict:
        state, slots = self.db.status()
        name = self.api.alias()
        if not name or state["active"] != name or state["pending"]:
            raise Failure("Run sync to finish publication before verification.")
        slot = slots[name]
        totals = self._verified(slot, serving=True, smoke=True)
        entries = self.corpus.publication(slot.publication)
        if self.db.pages(name) != {pid: Page.from_entry(e) for pid, e in entries.items()}:
            raise Failure("Serving inventory differs from the verified manifest.")
        for group in chunks(list(entries), 128):
            records = self.db.records(name, group)
            wanted = {r.id: r for packed in records.values() for r in unpack(packed)}
            if wanted:
                verify_points(self.api.scroll(name, group), wanted)
        self._verified(slot, serving=True)
        return {"outcome": "verified", "collection": name, **totals}

    def plan(self, *, allow_large_drop=False) -> Plan | dict:
        state, slots = self.db.status()
        if state["pending"]:
            return {"outcome": "pending", "collection": state["pending"]}
        name = self.api.alias()
        if name != state["active"] or (name and name not in slots):
            raise Failure(
                "Serving alias differs from the managed inventory. Inspect status before writing."
            )
        if not name and self.api.exists(self.cfg.alias):
            raise Failure("The chosen INDEX_ALIAS is already a collection.")
        active = slots.get(name)
        totals = self._verified(active, serving=True) if active else None
        blue, green = self.cfg.slots
        target = green if name == blue else blue
        staging = slots.get(target)
        resume = staging and not staging.verified
        publication = staging.publication if resume else self.db.publication()
        if not publication:
            return {"outcome": "waiting_for_publication"}
        if (
            active
            and not resume
            and active.publication["contents_sha256"] == publication["contents_sha256"]
        ):
            return {"outcome": "unchanged", "collection": name, **totals}
        entries = self.corpus.publication(publication)
        points = sum(e["counts"]["chunks"] for e in entries.values())
        if (
            active
            and not allow_large_drop
            and (len(entries) < totals["pages"] * 0.8 or points < totals["points"] * 0.8)
        ):
            raise Failure(
                "Page or chunk count fell by over 20%. Review the publication before --allow-large-drop."
            )
        return Plan(active, target, staging, publication, entries, points)

    def preview(self) -> dict:
        plan = self.plan(allow_large_drop=True)
        if isinstance(plan, dict):
            return plan
        old = self.db.pages(plan.active.name if plan.active else None)
        desired = {pid: Page.from_entry(e) for pid, e in plan.entries.items()}
        return {
            "outcome": "planned",
            "collection": plan.target,
            "pages": len(desired),
            "points": plan.points,
            "added": len(desired.keys() - old.keys()),
            "removed": len(old.keys() - desired.keys()),
            "changed": sum(old[k] != desired[k] for k in old.keys() & desired.keys()),
            "resuming": bool(plan.staging and not plan.staging.verified),
        }

    def _staging(self, plan: Plan) -> Staging:
        slot = plan.staging
        if slot and slot.retired_seconds is not None and slot.retired_seconds < self.cfg.grace:
            raise Paused("Previous collection is inside the rollback window. Retry later.")
        if self.api.exists(plan.target):
            self.api.schema(plan.target)
            checkpoint = self.api.checkpoint(plan.target)
            if checkpoint["aliases"] or checkpoint["name"] != plan.target:
                raise Failure("Staging must be an unaliased canonical collection.")
            if not slot and (checkpoint["points"] or not checkpoint["version"].endswith(":0")):
                raise Failure("Refusing to adopt a populated collection without a verified inventory.")
        elif slot:
            raise Failure("Staging collection is missing. Restore it or use a new INDEX_ALIAS.")
        else:
            checkpoint = self.api.create(plan.target, self.guard)
        version = checkpoint["version"]
        if slot:
            if slot.profile != PROFILE or slot.version.split(":")[0] != version.split(":")[0]:
                raise Failure("Staging profile or collection identity changed.")
            if slot.dirty_pages and version != slot.version and not checkpoint["last_write_id"]:
                raise Failure("Staging was restored or changed outside the interrupted batch.")
            if not slot.dirty_pages and (
                version != slot.version or checkpoint["points"] != self.db.totals(slot.name)["points"]
            ):
                raise Failure("Staging changed outside the recorded batch. Check the inventory.")
        self.db.begin(plan.target, version, plan.publication)
        return Staging(self.api, plan.target, version, self.guard)

    def _finish_pending(self, state: dict, slots: dict[str, Slot]) -> dict:
        old, target = state["active"], state["pending"]
        actual = self.api.alias()
        candidate = slots[target]
        if actual == old:
            versions = {target: candidate.version}
            if old:
                self._verified(slots[old], serving=True)
                versions[old] = slots[old].version
            self._verified(candidate, serving=False, smoke=True)
            self.api.switch(old, target, versions, self.guard)
        elif actual != target:
            raise Failure("Unexpected alias target during publication.")
        totals = self._verified(candidate, serving=True)
        self.db.finish_switch(target)
        return {"outcome": "published", "alias": self.cfg.alias, "collection": target, **totals}

    def sync(self, *, allow_large_drop=False, rollback_to=None) -> dict:
        self.deadline = time.monotonic() + self.cfg.run_seconds
        self.api.check()
        with self.db.lease() as acquired:
            if not acquired:
                return {"outcome": "already_running"}
            state, slots = self.db.status()
            if state["pending"]:
                if rollback_to and rollback_to != state["pending"]:
                    raise Failure("Complete the pending publication before rollback.")
                return self._finish_pending(state, slots)
            if rollback_to:
                return self._rollback(rollback_to, state, slots)
            plan = self.plan(allow_large_drop=allow_large_drop)
            if isinstance(plan, dict):
                return plan
            self.guard()
            stage = self._staging(plan)
            LOG.info(
                "Preparing %s with %d pages and %d points", plan.target, len(plan.entries), plan.points
            )
            indexer = Indexer(self.db, stage, plan.active, self.corpus, self.encoder, self.guard)
            indexer.build(plan.entries, plan.staging.dirty_pages if plan.staging else [])
            self.guard()
            checkpoint = self.api.checkpoint(plan.target)
            if (
                checkpoint["version"] != stage.version
                or checkpoint["aliases"]
                or checkpoint["points"] != plan.points
                or self.api.count(plan.target) != plan.points
            ):
                raise Failure("Unexpected version, alias or point count at the end of staging.")
            self.db.prepare_switch(plan.target, stage.version)
            return {**self._finish_pending(*self.db.status()), "progress": dict(indexer.counters)}

    def _rollback(self, name: str, state: dict, slots: dict[str, Slot]) -> dict:
        if not state["active"] or name not in slots or self.api.alias() != state["active"]:
            raise Failure("Specify a retained collection from status.")
        if state["active"] == name:
            self._verified(slots[name], serving=True)
            return {"outcome": "unchanged", "collection": name}
        self._verified(slots[name], serving=False, smoke=True)
        self.db.prepare_switch(name, slots[name].version)
        return self._finish_pending(*self.db.status())
