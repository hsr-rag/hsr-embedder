"""Exercise ordering, concurrency and failure boundaries without requiring CUDA."""

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

from hsr_embedder.config import Config, Failure
from hsr_embedder.encoder import MAX_LENGTH
from hsr_embedder.parallel import EncoderPool, distribute


@pytest.fixture
def replicas(monkeypatch):
    created = []
    barrier = threading.Barrier(2, timeout=10)

    class Worker:
        def __init__(self, cfg, *, device, folder=None):
            self.device = device
            self.loaded = None
            self.seen = []
            self.fail = False
            self.gate = False
            created.append(self)

        def _load(self):
            self.loaded = threading.get_ident()

        @staticmethod
        def tokenizer(texts, **kwargs):
            return {"input_ids": [[int(text)] * (int(text) + 1) for text in texts]}

        def _encode_batch(self, tokens, batch, output):
            assert self.loaded == threading.get_ident()
            self.seen.append(batch)
            if self.gate:
                barrier.wait()
            if self.fail:
                raise Failure("GPU batch failed")
            for index in batch:
                output[index] = {"source": tokens[index][0]}

        @staticmethod
        def encode(texts):
            return [{"source": int(t)} for t in texts]

    monkeypatch.setattr("hsr_embedder.parallel.Encoder", Worker)
    monkeypatch.setattr("hsr_embedder.parallel.execution_devices", lambda *args: ["cuda:0", "cuda:1"])
    monkeypatch.setattr("hsr_embedder.parallel.snapshot", lambda _: Path("verified-model"))
    cfg = Config("", "", "", "", "", "", batch_size=2, token_budget=32)
    with closing(EncoderPool(cfg)) as pool:
        yield pool, created


def test_workers_run_concurrently_and_restore_input_order(replicas):
    pool, workers = replicas
    pool._load()
    for worker in workers:
        worker.gate = True
    result = pool.encode(["4", "1", "3", "2"])
    assert result == [{"source": n} for n in (4, 1, 3, 2)]
    assert all(worker.seen for worker in workers)
    assert len({worker.loaded for worker in workers}) == 2
    assert len({id(worker) for worker in workers}) == 2
    assert sum(len(batch) for worker in workers for batch in worker.seen) == 4


def test_scheduler_splits_small_groups_and_keeps_limits():
    jobs = distribute([[1] * 10 for _ in range(3)], 32, 8192, 8)
    assert sorted(i for job in jobs for i in job) == [0, 1, 2]
    assert len(jobs) == 3
    assert distribute([], 32, 8192, 2) == []
    tokens = [[1] * n for n in (4, 1, 12, 2, 9, 7, 15)]
    jobs = distribute(tokens, 3, 24, 2)
    assert sorted(i for job in jobs for i in job) == list(range(len(tokens)))
    assert all(len(job) <= 3 and len(job) * max(len(tokens[i]) for i in job) <= 24 for job in jobs)
    with pytest.raises(Failure, match="model limit"):
        distribute([[1] * (MAX_LENGTH + 1)], 32, 8192, 2)


def test_failed_worker_drains_other_gpu_before_returning(replicas):
    pool, workers = replicas
    pool._load()
    failed = threading.Event()
    slow_started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def fail(*args):
        assert slow_started.wait(10)
        failed.set()
        raise Failure("GPU batch failed")

    def slow(tokens, batch, output):
        slow_started.set()
        assert release.wait(10)
        for index in batch:
            output[index] = {"source": tokens[index][0]}
        finished.set()

    workers[0]._encode_batch = fail
    workers[1]._encode_batch = slow
    with ThreadPoolExecutor(max_workers=1) as caller:
        task = caller.submit(pool.encode, ["1", "2", "3", "4"])
        try:
            assert failed.wait(10)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(Failure, match="GPU batch failed"):
            task.result(timeout=10)
    assert finished.is_set()
    workers[0]._encode_batch = workers[0].__class__._encode_batch.__get__(workers[0])
    workers[1]._encode_batch = workers[1].__class__._encode_batch.__get__(workers[1])
    assert pool.encode(["2", "1"]) == [{"source": 2}, {"source": 1}]


def test_failed_replica_initialization_closes_workers(monkeypatch, replicas):
    pool, workers = replicas
    from hsr_embedder import parallel

    created_pools = []

    def executor(**kwargs):
        result = ThreadPoolExecutor(**kwargs)
        created_pools.append(result)
        return result

    monkeypatch.setattr(parallel, "ThreadPoolExecutor", executor)
    original = parallel.Encoder._load

    def load(worker):
        if worker.device == "cuda:1":
            raise Failure("Cannot load replica")
        original(worker)

    monkeypatch.setattr(parallel.Encoder, "_load", load)
    with pytest.raises(Failure, match="Cannot load replica"):
        pool.encode(["1", "2"])
    assert not pool.workers and not pool.pools
    assert len(created_pools) == 2
    for executor_pool in created_pools:
        with pytest.raises(RuntimeError, match="shutdown"):
            executor_pool.submit(lambda: None)


def test_scheduler_restores_order_across_multiple_batches(replicas):
    pool, workers = replicas
    texts = ["8", "2", "6", "1", "7", "3", "5", "4", "9"]
    assert pool.encode(texts) == [{"source": int(text)} for text in texts]
    jobs = [batch for worker in workers for batch in worker.seen]
    assert len(jobs) > len(workers)
    assert sorted(index for job in jobs for index in job) == list(range(len(texts)))


def test_incomplete_output_is_rejected(replicas):
    pool, workers = replicas
    pool._load()
    workers[0]._encode_batch = lambda *args: None
    with pytest.raises(Failure, match="incomplete"):
        pool.encode(["1", "2"])


def test_single_device_and_cpu_fallback_avoid_thread_pool(monkeypatch, replicas):
    pool, workers = replicas
    monkeypatch.setattr("hsr_embedder.parallel.execution_devices", lambda *args: ["cpu"])
    assert pool.encode(["1", "2"]) == [{"source": 1}, {"source": 2}]
    assert not pool.pools
    assert pool.encode([]) == []
    pool.close()
    with pytest.raises(Failure, match="closed"):
        pool.encode(["1"])
