"""Synchronous Quadrant API with conditional staging writes and alias publication."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from functools import partial
from uuid import uuid4

from qdrant_client import QdrantClient, models
from qdrant_client.common.client_exceptions import ResourceExhaustedResponse
from qdrant_client.context_headers import headers
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from .config import Config, Failure
from .encoder import DIMENSIONS, MODEL, PROFILE, REVISION, validate
from .retry import TRANSIENT, Temporary, retry, retry_after

FEATURES = {"atomic_aliases", "staging_versions", "copy_points", "payload_indexes"}
INDEXES = {"page_id": "integer", "lane": "keyword", "language": "keyword", "evidence": "keyword"}
METADATA = {"model": MODEL, "revision": REVISION, "profile": PROFILE, "protect_aliases": True}


class IndexedCollection(models.CreateCollection):
    """Quadrant creates the filter indexes in the same operation as the collection."""

    payload_indexes: dict[str, str]


class ConditionalSwap(models.ChangeAliasesOperation):
    """Additional catalog preconditions sent through the official SDK's aliases API."""

    expected_aliases: dict[str, str | None]
    expected_versions: dict[str, str]


def chunks(items: list, size: int) -> Iterator[list]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def next_version(version: str) -> str:
    collection_id, head = version.split(":")
    return f"{collection_id}:{int(head) + 1}"


class Rejected(Failure):
    def __init__(self, status: int):
        super().__init__(f"Quadrant rejected a request (HTTP {status}).")
        self.status = status


class Gateway:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.client = QdrantClient(
            url=cfg.url,
            port=443,
            api_key=cfg.key,
            prefer_grpc=False,
            timeout=90,
            headers={"Authorization": "Bearer " + cfg.token} if cfg.token else {},
            trust_env=False,
            check_compatibility=False,
        )

    def close(self):
        self.client.close()

    @staticmethod
    def once(operation, *args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except ResourceExhaustedResponse as exc:
            raise Temporary("HTTP 429", exc.retry_after_s) from None
        except UnexpectedResponse as exc:
            if exc.status_code in TRANSIENT:
                raise Temporary(
                    f"HTTP {exc.status_code}", retry_after(exc.headers.get("retry-after"))
                ) from None
            raise Rejected(exc.status_code) from None
        except (ResponseHandlingException, json.JSONDecodeError):
            raise Temporary("connection or response") from None

    def read(self, operation, *args, **kwargs):
        return retry("Quadrant", partial(self.once, operation, *args, **kwargs), self.cfg.attempts)

    def extension(self, path: str):
        return self.read(self.client.http.client.request, type_=dict, method="GET", url=path)

    def check(self, write=True):
        if not self.extension("/readyz").get("ready"):
            raise Failure("Quadrant is recovering.")
        capabilities = self.extension("/capabilities")
        if not FEATURES.issubset(capabilities["features"]):
            raise Failure("Quadrant requires the blue-green publication API.")
        if write and capabilities["permission"] != "write":
            raise Failure("QUADRANT_KEY needs project write access.")
        return capabilities

    def alias(self) -> str | None:
        aliases = self.read(self.client.get_aliases).aliases
        return next((a.collection_name for a in aliases if a.alias_name == self.cfg.alias), None)

    def exists(self, name: str) -> bool:
        return self.read(self.client.collection_exists, name)

    def checkpoint(self, name: str) -> dict:
        return self.extension(f"/collections/{name}/checkpoint")

    def count(self, name: str) -> int:
        return self.read(self.client.count, name, exact=True).count

    def schema(self, name: str, *, publishing=False):
        def check():
            info = self.once(self.client.get_collection, name)
            params = info.config.params
            dense = params.vectors["dense"]
            sparse = params.sparse_vectors or {}
            if (
                info.config.metadata != METADATA
                or dense.size != DIMENSIONS
                or dense.distance != models.Distance.COSINE
                or dense.datatype not in (None, models.Datatype.FLOAT32)
                or not dense.on_disk
                or not params.on_disk_payload
                or "sparse" not in sparse
                or not sparse["sparse"].index
                or not sparse["sparse"].index.on_disk
                or any(
                    field not in info.payload_schema or info.payload_schema[field].data_type != kind
                    for field, kind in INDEXES.items()
                )
            ):
                raise Failure(
                    "Collection schema or encoder profile mismatch. Choose a fresh INDEX_ALIAS."
                )
            if info.optimizer_status != "ok" or info.status == models.CollectionStatus.RED:
                raise Failure("The Quadrant optimizer reported an error.")
            if publishing and info.status != models.CollectionStatus.GREEN:
                raise Temporary("finishing optimization")

        retry("Collection health", check, self.cfg.attempts)

    def create(self, name: str, guard: Callable[[], None]):
        spec = IndexedCollection(
            vectors={
                "dense": models.VectorParams(
                    size=DIMENSIONS,
                    distance=models.Distance.COSINE,
                    datatype=models.Datatype.FLOAT32,
                    on_disk=True,
                )
            },
            sparse_vectors={
                "sparse": models.SparseVectorParams(index=models.SparseIndexParams(on_disk=True))
            },
            on_disk_payload=True,
            payload_indexes=INDEXES,
            metadata=METADATA,
        )

        def create_once():
            guard()
            try:
                self.once(
                    self.client.http.collections_api.create_collection, name, create_collection=spec
                )
            except Rejected as exc:
                if exc.status != 409:
                    raise
            # A prior attempt might have committed and then lost the response.
            if not self.exists(name):
                raise Failure("Collection name is already in use.")

        retry("Collection creation", create_once, self.cfg.attempts)
        self.schema(name)
        checkpoint = self.checkpoint(name)
        if (
            checkpoint["name"] != name
            or checkpoint["aliases"]
            or checkpoint["points"]
            or not checkpoint["version"].endswith(":0")
        ):
            raise Failure("A new staging collection must be empty and unaliased.")
        return checkpoint

    def retrieve(self, name: str, ids: list[str], vectors=False) -> Iterator[dict]:
        for batch in chunks(ids, 128 if vectors else 256):
            result = self.read(
                self.client.retrieve, name, ids=batch, with_payload=True, with_vectors=vectors
            )
            for point in result:
                yield point.model_dump(mode="json")

    def scroll(self, name: str, pages: list[int] | None = None, limit=256) -> Iterator[dict]:
        selector = None
        if pages is not None:
            selector = models.Filter(
                must=[models.FieldCondition(key="page_id", match=models.MatchAny(any=pages))]
            )
        offset = None
        while True:
            points, cursor = self.read(
                self.client.scroll,
                name,
                scroll_filter=selector,
                offset=offset,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                yield point.model_dump(mode="json")
            if cursor is None:
                return
            if cursor == offset:
                raise Failure("Quadrant returned a repeated scroll cursor.")
            offset = cursor

    def smoke(self, name: str):
        point = next(self.scroll(name, limit=1), None)
        if point is None:
            raise Failure("Cannot publish an empty collection.")
        stored = next(self.retrieve(name, [point["id"]], vectors=True))
        vector = validate(stored["vector"])
        search = {"query": vector["dense"], "using": "dense", "limit": 1}
        if vector["sparse"]["indices"]:
            search = {
                "prefetch": [
                    models.Prefetch(query=vector["dense"], using="dense", limit=10),
                    models.Prefetch(
                        query=models.SparseVector(**vector["sparse"]), using="sparse", limit=10
                    ),
                ],
                "query": models.FusionQuery(fusion=models.Fusion.RRF),
                "limit": 1,
            }
        result = self.read(self.client.query_points, name, **search)
        if not result.points:
            raise Failure("Retrieval check failed.")

    def switch(self, old: str | None, target: str, versions: dict, guard: Callable[[], None]):
        actions = []
        if old is not None:
            actions.append({"delete_alias": {"alias_name": self.cfg.alias}})
        actions.append({"create_alias": {"alias_name": self.cfg.alias, "collection_name": target}})
        body = ConditionalSwap(
            expected_aliases={self.cfg.alias: old}, expected_versions=versions, actions=actions
        )

        def publish():
            guard()
            try:
                self.once(self.client.http.aliases_api.update_aliases, change_aliases_operation=body)
            except Rejected as exc:
                if exc.status != 409:
                    raise
            if self.alias() != target or self.checkpoint(target)["version"] != versions[target]:
                raise Failure("Alias or candidate changed during publication.")

        retry("Alias switch", publish, self.cfg.attempts)


class Staging:
    """The gateway has one writer. Each request consumes exactly one version."""

    def __init__(self, gateway: Gateway, name: str, version: str, guard: Callable[[], None]):
        self.api = gateway
        self.name = name
        self.version = version
        self.guard = guard

    def _send(self, op: str, body: dict):
        write_id = str(uuid4())
        client = self.api.client
        if op == "upsert":
            points = [models.PointStruct(**p) for p in body["points"]]
            operation = partial(client.upsert, self.name, points=points, wait=True)
        elif op == "delete":
            operation = partial(client.delete, self.name, points_selector=body["points"], wait=True)
        elif op == "copy":
            operation = partial(
                client.http.client.request,
                type_=dict,
                method="POST",
                url=f"/collections/{self.name}/points/copy",
                json=body,
            )
        else:
            raise ValueError("Unsupported staging operation.")
        expected = next_version(self.version)

        def write():
            self.guard()
            try:
                with headers({"X-Quadrant-Staging": self.version, "X-Quadrant-Write-Id": write_id}):
                    response = self.api.once(operation)
                status = response["result"]["status"] if op == "copy" else response.status
                if status != models.UpdateStatus.COMPLETED:
                    raise Temporary("missing acknowledgement")
            except Rejected as exc:
                if exc.status != 409:
                    raise
                # A delayed response may have arrived after the catalog commit.
                checkpoint = self.api.checkpoint(self.name)
                if (
                    checkpoint["version"] != expected
                    or checkpoint["last_write_id"] != write_id
                    or checkpoint["aliases"]
                ):
                    raise Failure("Staging changed. Resume to reconcile the affected pages.") from None

        retry("Quadrant write", write, self.api.cfg.attempts)
        self.version = expected

    def write(self, op: str, items: list, **options):
        for batch in chunks(items, self.api.cfg.point_batch):
            self._batch(op, batch, options)

    def _batch(self, op: str, items: list, options: dict):
        body = {**options, "ids" if op == "copy" else "points": items}
        raw = json.dumps(body, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
        if len(raw) <= 7 * 1024**2:
            try:
                self._send(op, body)
                return
            except Rejected as exc:
                if exc.status != 413:
                    raise
        if len(items) == 1:
            raise Failure("A single point exceeds the Quadrant batch limit.")
        middle = len(items) // 2
        self._batch(op, items[:middle], options)
        self._batch(op, items[middle:], options)
