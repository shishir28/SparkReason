import pytest
import torch

from spark_reason.device import get_device

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(autouse=True)
def restore_precision():
    # get_device() mutates global backend flags; reset them so tests don't leak into each other.
    matmul = torch.backends.cuda.matmul.fp32_precision
    conv = torch.backends.cudnn.conv.fp32_precision
    yield
    torch.backends.cuda.matmul.fp32_precision = matmul
    torch.backends.cudnn.conv.fp32_precision = conv


def test_returns_cuda_or_cpu_device():
    device = get_device()
    assert isinstance(device, torch.device)
    assert device.type in {"cuda", "cpu"}


def test_falls_back_to_cpu_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert get_device() == torch.device("cpu")


@cuda_only
def test_enables_tf32_by_default():
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    assert get_device().type == "cuda"
    assert torch.backends.cuda.matmul.fp32_precision == "tf32"
    assert torch.backends.cudnn.conv.fp32_precision == "tf32"


@cuda_only
def test_leaves_precision_alone_when_disabled():
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    get_device(enable_tensor_cores=False)
    assert torch.backends.cuda.matmul.fp32_precision == "ieee"


@cuda_only
def test_uses_legacy_tf32_flags_before_torch_2_11(monkeypatch):
    # torch.compile in 2.9/2.10 only reads allow_tf32, so the old API must be used there.
    monkeypatch.setattr(torch, "__version__", "2.10.0+cu130")
    set_attrs = []
    real_setattr = type(torch.backends.cuda.matmul).__setattr__

    def spy(self, name, value):
        set_attrs.append(name)
        real_setattr(self, name, value)

    monkeypatch.setattr(type(torch.backends.cuda.matmul), "__setattr__", spy)
    get_device()
    assert "allow_tf32" in set_attrs
