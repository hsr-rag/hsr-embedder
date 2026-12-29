"""Read local configuration or the environment supplied by the Kaggle notebook."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

REQUIRED = (
    "DB_URL",
    "AWS_ENDPOINT",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "QUADRANT_URL",
    "QUADRANT_KEY",
)


class Failure(Exception):
    """A safe message for the notebook. Never include a service response or URL."""


class Paused(Failure):
    """Stop at a recoverable boundary."""


def environment(source_env: Path | None = None) -> dict[str, str]:
    source = {}
    if source_env is not None:
        if not source_env.is_file():
            raise Failure("The supplied scraper environment file is missing.")
        values = dotenv_values(source_env, interpolate=False)
        for key in (
            "DB_URL",
            "AWS_ENDPOINT",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "S3_REGION",
            "S3_BUCKET",
        ):
            if values.get(key):
                source[key] = values[key]
    local = {key: value for key, value in dotenv_values(".env", interpolate=False).items() if value}
    return {**source, **local, **os.environ}


def database_url(env: Mapping[str, str]) -> str:
    value = env.get("DB_URL", "").strip()
    url = urlsplit(value)
    if url.scheme not in {"postgres", "postgresql"} or not url.hostname or url.fragment:
        raise Failure("DB_URL must be a URL-encoded PostgreSQL URI for the scraper.")
    return value


def endpoint(env: Mapping[str, str], name: str) -> str:
    value = env[name].strip().rstrip("/")
    url = urlsplit(value)
    local = url.scheme == "http" and url.hostname in ("localhost", "127.0.0.1", "::1")
    if (
        (url.scheme != "https" and not local)
        or not url.hostname
        or url.username
        or url.query
        or url.fragment
    ):
        raise Failure(f"{name} must be an HTTPS endpoint without credentials or a query.")
    return value


@dataclass(frozen=True, repr=False)
class Config:
    db_url: str
    endpoint: str
    access_key: str
    secret_key: str
    url: str
    key: str
    token: str = field(default="", repr=False)
    bucket: str = "hsr-rag"
    region: str = "us-east-1"
    alias: str = "hsr"
    device: str = "gpu"
    gpu_count: int = 0
    batch_size: int = 32
    token_budget: int = 8192
    point_batch: int = 128
    workers: int = 4
    requests_per_second: int = 8
    attempts: int = 8
    run_seconds: int = 36000
    grace: int = 300

    @property
    def slots(self) -> tuple[str, str]:
        return f"{self.alias}_blue", f"{self.alias}_green"

    @classmethod
    def load(cls, env: Mapping[str, str]) -> Config:
        def number(name: str, default: int, low: int, high: int) -> int:
            try:
                value = int(env.get(name, str(default)))
                if low <= value <= high:
                    return value
            except ValueError:
                pass
            raise Failure(f"{name} must be an integer between {low} and {high}.")

        missing = [name for name in REQUIRED if not env.get(name, "").strip()]
        if missing:
            raise Failure("Missing settings " + ", ".join(missing))
        alias = env.get("INDEX_ALIAS", "hsr")
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,41}", alias):
            raise Failure(
                "INDEX_ALIAS needs 1 to 42 lowercase letters, digits, underscores or hyphens."
            )
        device = env.get("EMBED_DEVICE", "gpu").lower()
        if device not in {"gpu", "cpu"}:
            raise Failure("Choose gpu or cpu for EMBED_DEVICE.")
        return cls(
            db_url=database_url(env),
            endpoint=endpoint(env, "AWS_ENDPOINT"),
            access_key=env["AWS_ACCESS_KEY_ID"].strip(),
            secret_key=env["AWS_SECRET_ACCESS_KEY"].strip(),
            url=endpoint(env, "QUADRANT_URL"),
            key=env["QUADRANT_KEY"].strip(),
            token=env.get("QUADRANT_HF_TOKEN", "").strip(),
            region=env.get("S3_REGION", "us-east-1"),
            bucket=env.get("S3_BUCKET", "hsr-rag"),
            alias=alias,
            device=device,
            gpu_count=number("EMBED_GPU_COUNT", 0, 0, 64),
            batch_size=number("EMBED_BATCH_SIZE", 32, 1, 512),
            token_budget=number("EMBED_TOKEN_BUDGET", 8192, 1, 131072),
            point_batch=number("POINT_BATCH_SIZE", 128, 1, 256),
            workers=number("HF_WORKERS", 4, 1, 16),
            requests_per_second=number("HF_REQUESTS_PER_SECOND", 8, 1, 100),
            attempts=number("RETRY_ATTEMPTS", 8, 1, 20),
            run_seconds=number("RUN_SECONDS", 36000, 1, 86400),
            grace=number("REUSE_GRACE_SECONDS", 300, 0, 86400),
        )
