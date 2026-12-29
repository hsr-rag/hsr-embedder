"""Bounded synchronous retries. Only replay operations that can be reconciled."""

from __future__ import annotations

import logging
import random
import threading
import time
from collections.abc import Callable
from email.utils import parsedate_to_datetime
from typing import TypeVar

from .config import Failure

T = TypeVar("T")
LOG = logging.getLogger("hsr")
TRANSIENT = frozenset({408, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524})


class Temporary(Exception):
    def __init__(self, reason: str, delay: float = 0):
        self.reason = reason
        self.delay = delay


def retry_after(value: str | None) -> float:
    if not value:
        return 0
    try:
        return max(0, int(value))
    except ValueError:
        try:
            return max(0, parsedate_to_datetime(value).timestamp() - time.time())
        except (TypeError, ValueError, OverflowError):
            return 0


class Limiter:
    """One clock for all S3 threads, including server-requested cooldowns."""

    def __init__(self, rate: int):
        self.lock = threading.Lock()
        self.interval = 1 / rate
        self.next_request = 0.0

    def wait(self):
        while True:
            with self.lock:
                remaining = self.next_request - time.monotonic()
                if remaining <= 0:
                    self.next_request = time.monotonic() + self.interval
                    return
            time.sleep(remaining)

    def pause(self, seconds: float):
        with self.lock:
            self.next_request = max(self.next_request, time.monotonic() + seconds)


def retry(
    name: str,
    operation: Callable[[], T],
    attempts: int,
    limiter: Limiter | None = None,
) -> T:
    for attempt in range(1, attempts + 1):
        try:
            if limiter:
                limiter.wait()
            return operation()
        except Temporary as exc:
            if attempt == attempts or exc.delay > 300:
                raise Failure(f"{name} unavailable after {attempt} attempts ({exc.reason}).") from None
            window = min(60.0, 2.0 ** (attempt - 1))
            delay = max(exc.delay, random.uniform(window / 2, window))
            LOG.warning("%s retry %d/%d in %.1fs (%s)", name, attempt, attempts, delay, exc.reason)
            if limiter:
                limiter.pause(delay)
            else:
                time.sleep(delay)
    raise ValueError("Retry attempts must be positive.")
