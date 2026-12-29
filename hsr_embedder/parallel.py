"""Synchronous inference with one bounded worker thread per selected CUDA GPU."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait

from .config import Config, Failure
from .encoder import Encoder, batches, execution_devices, snapshot

LOG = logging.getLogger("hsr")


def distribute(tokens: list[list[int]], limit: int, budget: int, replicas: int) -> list[list[int]]:
    jobs = list(batches(list(map(len, tokens)), limit, budget))
    # Give small groups a chance to use each GPU too, without exceeding either
    # per-device limit. A single input always stays on one GPU.
    while len(jobs) < min(replicas, len(tokens)):
        index = max(range(len(jobs)), key=lambda i: len(jobs[i]))
        job = jobs.pop(index)
        middle = len(job) // 2
        jobs.extend((job[:middle], job[middle:]))
    return sorted(jobs, key=lambda job: len(job) * max(len(tokens[i]) for i in job), reverse=True)


class EncoderPool:
    """Return ordered results only after all GPU batches complete successfully."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.workers: list[Encoder] = []
        self.pools: list[ThreadPoolExecutor] = []
        self.lock = threading.Lock()
        self.closed = False

    def _load(self):
        devices = execution_devices(self.cfg.device, self.cfg.gpu_count)
        if len(devices) == 1:
            self.workers = [Encoder(self.cfg, device=devices[0])]
            return
        folder = snapshot(self.cfg.attempts)
        LOG.info("Using %d embedding GPUs %s", len(devices), ", ".join(devices))
        try:
            # Load sequentially to limit temporary host memory and verify model
            # files once. Each thread keeps its own CUDA current-device state.
            for device in devices:
                worker = Encoder(self.cfg, device=device, folder=folder)
                pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=device.replace(":", "-"))
                self.workers.append(worker)
                self.pools.append(pool)
                pool.submit(worker._load).result()
        except BaseException:
            self._shutdown()
            raise

    def encode(self, texts: list[str]) -> list[dict]:
        with self.lock:
            if self.closed:
                raise Failure("The embedding workers have been closed.")
            if not texts:
                return []
            if not self.workers:
                self._load()
            if not self.pools:
                return self.workers[0].encode(texts)
            tokens = self.workers[0].tokenizer(
                texts, padding=False, truncation=False, return_attention_mask=False
            )["input_ids"]
            jobs = iter(
                distribute(tokens, self.cfg.batch_size, self.cfg.token_budget, len(self.workers))
            )
            output = [{} for _ in texts]
            pending: dict[Future, int] = {}

            def submit(index: int):
                job = next(jobs, None)
                if job is not None:
                    future = self.pools[index].submit(
                        self.workers[index]._encode_batch, tokens, job, output
                    )
                    pending[future] = index

            try:
                for index in range(len(self.workers)):
                    submit(index)
                while pending:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    # Observe all completed failures before scheduling more work.
                    for future in done:
                        future.result()
                    for future in done:
                        submit(pending.pop(future))
            finally:
                for future in pending:
                    future.cancel()
                # A failing or interrupted call cannot leave a previous batch
                # mutating output while another page group starts.
                wait(pending)
            if any(not item for item in output):
                raise Failure("An embedding worker returned an incomplete batch.")
            return output

    def _shutdown(self):
        for pool in self.pools:
            pool.shutdown(wait=True, cancel_futures=True)
        self.pools.clear()
        self.workers.clear()

    def close(self):
        with self.lock:
            self.closed = True
            self._shutdown()
