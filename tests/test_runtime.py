"""Verify device selection executes on the requested PyTorch backend."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hsr_embedder.config import REQUIRED, Config, Failure
from hsr_embedder.encoder import execution_devices, runtime_info


def test_cpu_runtime_executes_a_tensor_operation():
    info = runtime_info("cpu")
    assert info["tensor_device"] == "cpu"
    assert info["dtype"] == "torch.float32"
    assert "gpu_name" not in info
    assert info["gpu_count"] == 0


def test_gpu_runtime_requires_working_cuda(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(Failure, match="GPU requested"):
        runtime_info("gpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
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
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(name="Test GPU", total_memory=16 * 1024**3),
    )
    assert runtime_info("gpu")["gpu_memory_mib"] == 16384
    allocate.assert_called_once_with(1, device="cuda:0")
    sync.assert_called_once_with("cuda:0")


def test_gpu_selection_uses_visible_devices_and_explicit_limit(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    assert execution_devices("gpu") == ["cuda:0", "cuda:1", "cuda:2"]
    assert execution_devices("gpu", 1) == ["cuda:0"]
    assert execution_devices("cpu", 2) == ["cpu"]
    with pytest.raises(Failure, match="visible"):
        execution_devices("gpu", 4)


def test_preflight_executes_on_every_selected_gpu(monkeypatch):
    import torch

    def allocate(_, *, device):
        result = Mock(device=device, dtype="torch.float32")
        result.item.return_value = 2
        value = Mock()
        value.__add__ = Mock(return_value=result)
        return value

    ones = Mock(side_effect=allocate)
    sync = Mock()
    monkeypatch.setattr(torch, "ones", ones)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(name=device, total_memory=16 * 1024**3),
    )
    info = runtime_info("gpu", 2)
    assert info["gpu_count"] == 2
    assert [entry["tensor_device"] for entry in info["devices"]] == ["cuda:0", "cuda:1"]
    assert [call.kwargs["device"] for call in ones.call_args_list] == ["cuda:0", "cuda:1"]
    assert [call.args[0] for call in sync.call_args_list] == ["cuda:0", "cuda:1"]


def test_gpu_count_configuration():
    env = dict.fromkeys(REQUIRED, "dummy")
    env.update(
        DB_URL="postgresql://user:password@localhost/test",
        AWS_ENDPOINT="https://bucket.example.com",
        QUADRANT_URL="https://gateway.example.com",
    )
    assert Config.load(env).gpu_count == 0
    assert Config.load({**env, "EMBED_GPU_COUNT": "2"}).gpu_count == 2
    for invalid in ("-1", "65", "all"):
        with pytest.raises(Failure, match="EMBED_GPU_COUNT"):
            Config.load({**env, "EMBED_GPU_COUNT": invalid})
