"""BGE-M3 inference. Import torch only when a batch actually needs encoding."""

from __future__ import annotations

import gc
import hashlib
import logging
import math
import os
from collections.abc import Iterator
from pathlib import Path

from .config import Config, Failure
from .retry import TRANSIENT, Temporary, retry, retry_after

MODEL = "BAAI/bge-m3"
REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
DIMENSIONS = 1024
MAX_LENGTH = 8192
FILES = {
    "config.json": "26159e7ad065073448460117eb24b7a4572f6f4e78eadff65dc0a11c052449fa",
    "tokenizer_config.json": "a62b2b6784f990259fddef5f16388693a8043be4f69179e6a5257eeb3f9abac4",
    "special_tokens_map.json": "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835",
    "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
    "tokenizer.json": "21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08",
    "sparse_linear.pt": "45c93804d2142b8f6d7ec6914ae23a1eee9c6a1d27d83d908a20d2afb3595ad9",
    "pytorch_model.bin": "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38",
}
PROFILE = hashlib.sha256(
    f"{MODEL}/{REVISION}/raw/cls-l2/fp32/max-{MAX_LENGTH}/lexical-max/no-idf/payload-1".encode()
).hexdigest()
LOG = logging.getLogger("hsr")


def snapshot(attempts: int) -> Path:
    from huggingface_hub import hf_hub_download
    from requests.exceptions import RequestException

    def fetch(filename: str) -> Path:
        try:
            path = hf_hub_download(MODEL, filename, revision=REVISION, token=False)
            return Path(path)
        except (OSError, RequestException) as exc:
            response = getattr(exc, "response", None)
            if response is not None and response.status_code not in TRANSIENT:
                raise Failure(f"Model host rejected download (HTTP {response.status_code}).") from None
            delay = retry_after(response.headers.get("Retry-After")) if response is not None else 0
            raise Temporary("model download", delay) from None

    for filename, digest in FILES.items():
        path = retry("Model", lambda name=filename: fetch(name), attempts)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise Failure(f"Model checksum failed for {filename}. Refresh the cached file.")
    return path.parent


def batches(lengths: list[int], limit: int, budget: int) -> Iterator[list[int]]:
    batch: list[int] = []
    for i in sorted(range(len(lengths)), key=lengths.__getitem__):
        if not 0 < lengths[i] <= MAX_LENGTH:
            raise Failure("Input exceeds the model limit. Check the parser profile.")
        if batch and (len(batch) == limit or (len(batch) + 1) * lengths[i] > budget):
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


def lexical(ids: list[int], weights: list[float], skip: set[int]) -> dict:
    by_token: dict[int, float] = {}
    for token, weight in zip(ids, weights, strict=True):
        if not math.isfinite(weight):
            raise Failure("Invalid lexical weight.")
        if token not in skip and weight > by_token.get(token, 0):
            by_token[token] = weight
    indices = sorted(by_token)
    return {"indices": indices, "values": [by_token[i] for i in indices]}


def validate(vector: dict) -> dict:
    dense = vector["dense"]
    if len(dense) != DIMENSIONS or not math.isclose(math.hypot(*dense), 1.0, abs_tol=0.001):
        raise Failure("Expected a finite, normalized 1024-dimensional vector.")
    sparse = vector["sparse"]
    ids, values = sparse["indices"], sparse["values"]
    if (
        len(ids) != len(values)
        or len(ids) > MAX_LENGTH
        or ids != sorted(set(ids))
        or any(type(i) is not int or not 0 <= i < 250002 for i in ids)
        or any(not math.isfinite(v) or v <= 0 for v in values)
    ):
        raise Failure("Invalid sparse indices or weights.")
    return vector


def check_device(device: str):
    if device == "gpu":
        import torch

        if not torch.cuda.is_available():
            raise Failure("GPU requested. Enable a Kaggle GPU or choose EMBED_DEVICE=cpu.")


def execution_devices(device: str, gpu_count: int = 0) -> list[str]:
    """Respect CUDA_VISIBLE_DEVICES and optionally limit the visible GPU count."""
    if device == "cpu":
        return ["cpu"]
    import torch

    check_device(device)
    available = torch.cuda.device_count()
    if not available or gpu_count > available:
        raise Failure("EMBED_GPU_COUNT exceeds the number of visible CUDA GPUs.")
    return [f"cuda:{index}" for index in range(gpu_count or available)]


def runtime_info(device: str, gpu_count: int = 0) -> dict:
    """Report PyTorch's device after executing an operation on that device."""
    import torch

    devices = []
    for target in execution_devices(device, gpu_count):
        try:
            probe = torch.ones(1, device=target) + 1
            if target.startswith("cuda:"):
                torch.cuda.synchronize(target)
            if probe.item() != 2:
                raise Failure("PyTorch device self-test failed.")
        except RuntimeError:
            raise Failure(
                "PyTorch cannot execute on the requested device. Check the runtime."
            ) from None
        entry = {"tensor_device": str(probe.device), "dtype": str(probe.dtype)}
        if target.startswith("cuda:"):
            props = torch.cuda.get_device_properties(target)
            entry.update(gpu_name=props.name, gpu_memory_mib=props.total_memory // 1024**2)
        devices.append(entry)
    result = {
        "torch_version": str(torch.__version__),
        "torch_cuda_version": torch.version.cuda,
        "gpu_count": len(devices) if device == "gpu" else 0,
        "devices": devices,
        **devices[0],
    }
    return result


class Encoder:
    """One model instance on one device. Shared by the single and multi-GPU paths."""

    def __init__(self, cfg: Config, *, device: str | None = None, folder: Path | None = None):
        self.cfg = cfg
        self.device = device or ("cuda:0" if cfg.device == "gpu" else "cpu")
        self.folder = folder
        self.model = None

    def _load(self):
        # This pipeline uses PyTorch. Kaggle's optional TensorFlow installation
        # can emit unrelated CUDA warnings while Transformers discovers backends.
        os.environ["USE_TF"] = "0"
        os.environ["USE_FLAX"] = "0"
        os.environ["USE_TORCH"] = "1"
        import torch
        from transformers import AutoModel, AutoTokenizer

        check_device(self.cfg.device)
        LOG.info("Loading %s %s on %s in FP32", MODEL, REVISION[:12], self.device)
        folder = self.folder or snapshot(self.cfg.attempts)
        torch.set_float32_matmul_precision("highest")
        if self.device.startswith("cuda:"):
            # Each replica runs on a dedicated thread. Current-device state is
            # thread-local and also directs empty_cache after an allocation error.
            torch.cuda.set_device(self.device)
            torch.backends.cudnn.allow_tf32 = False
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.skip = {
            self.tokenizer.cls_token_id,
            self.tokenizer.eos_token_id,
            self.tokenizer.pad_token_id,
            self.tokenizer.unk_token_id,
        }
        self.head = torch.nn.Linear(DIMENSIONS, 1)
        self.head.load_state_dict(
            torch.load(folder / "sparse_linear.pt", map_location="cpu", weights_only=True)
        )
        self.head.to(self.device, dtype=torch.float32).eval()
        self.model = (
            AutoModel.from_pretrained(
                folder,
                local_files_only=True,
                use_safetensors=False,
                weights_only=True,
                dtype=torch.float32,
            )
            .to(self.device)
            .eval()
        )
        parameter = next(self.model.parameters())
        head = next(self.head.parameters())
        expected = torch.device(self.device)
        if parameter.device != expected or head.device != expected:
            raise Failure("Model device differs from the requested device.")
        LOG.info("Model ready on %s in %s", parameter.device, parameter.dtype)
        self._device_reported = False

    def encode(self, texts: list[str]) -> list[dict]:
        if not texts:
            return []
        if self.model is None:
            self._load()
        tokens = self.tokenizer(texts, padding=False, truncation=False, return_attention_mask=False)[
            "input_ids"
        ]
        result = [{} for _ in texts]
        for batch in batches(list(map(len, tokens)), self.cfg.batch_size, self.cfg.token_budget):
            self._encode_batch(tokens, batch, result)
        return result

    def _encode_batch(self, tokens: list[list[int]], batch: list[int], output: list[dict]):
        import torch

        try:
            vectors = self._forward([tokens[i] for i in batch])
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1 or not self.device.startswith("cuda:"):
                raise Failure(
                    "Out of memory encoding a single batch. Reduce the budget or use CPU."
                ) from None
        else:
            for index, vector in zip(batch, vectors, strict=True):
                output[index] = validate(vector)
            return
        # The exception and its traceback must be released before retrying.
        gc.collect()
        torch.cuda.empty_cache()
        middle = len(batch) // 2
        LOG.warning("Splitting a %d-text batch after CUDA allocation failure", len(batch))
        self._encode_batch(tokens, batch[:middle], output)
        self._encode_batch(tokens, batch[middle:], output)

    def _forward(self, ids: list[list[int]]) -> list[dict]:
        import torch

        with torch.inference_mode():
            inputs = self.tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(
                self.device
            )
            hidden = self.model(**inputs).last_hidden_state
            if hidden.device != torch.device(self.device):
                raise Failure("Model output device differs from the requested device.")
            if not self._device_reported:
                LOG.info("Encoding tensors on %s in %s", hidden.device, hidden.dtype)
                self._device_reported = True
            dense = torch.nn.functional.normalize(hidden[:, 0], dim=-1).cpu().tolist()
            weights = self.head(hidden).squeeze(-1).relu().cpu().tolist()
        return [
            {"dense": row, "sparse": lexical(tokens, values[: len(tokens)], self.skip)}
            for row, tokens, values in zip(dense, ids, weights, strict=True)
        ]
