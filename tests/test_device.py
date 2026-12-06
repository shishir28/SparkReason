import torch

from spark_reason.device import get_device


def test_returns_cuda_or_cpu_device():
    device = get_device()
    assert isinstance(device, torch.device)
    assert device.type in {"cuda", "cpu"}


def test_prefers_cuda_when_available(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert get_device().type == "cuda"


def test_falls_back_to_cpu_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert get_device() == torch.device("cpu")
