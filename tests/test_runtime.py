"""Verify device selection executes on the requested PyTorch backend."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hsr_embedder.config import Failure
from hsr_embedder.encoder import runtime_info


def test_cpu_runtime_executes_a_tensor_operation():
    info = runtime_info("cpu")
    assert info["tensor_device"] == "cpu"
    assert info["dtype"] == "torch.float32"
    assert "gpu_name" not in info


def test_gpu_runtime_requires_working_cuda(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(Failure, match="GPU requested"):
        runtime_info("gpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "ones", Mock(side_effect=RuntimeError("driver detail")))
    with pytest.raises(Failure, match="cannot execute") as error:
        runtime_info("gpu")
    assert "driver detail" not in str(error.value)


def test_gpu_runtime_reports_device_after_cuda_operation(monkeypatch):
    import torch

    tensor = Mock(device="cuda:0", dtype="torch.float32")
    tensor.item.return_value = 2
    ones = Mock()
    ones.__add__ = Mock(return_value=tensor)
    allocate = Mock(return_value=ones)
    sync = Mock()
    monkeypatch.setattr(torch, "ones", allocate)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(name="Test GPU", total_memory=16 * 1024**3),
    )
    assert runtime_info("gpu")["gpu_memory_mib"] == 16384
    allocate.assert_called_once_with(1, device="cuda")
    sync.assert_called_once()
