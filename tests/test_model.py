import pytest
import torch
from reasoning_from_scratch.qwen3 import QWEN_CONFIG_06_B

import spark_reason.model as model_mod
from spark_reason.model import (
    MODEL_DIR,
    load_model_and_tokenizer,
    load_reasoning_tokenizer,
)

CPU = torch.device("cpu")


class TinyModel(torch.nn.Module):
    """Stand-in for Qwen3Model so tests don't build 0.6B parameters."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.linear = torch.nn.Linear(2, 2)


class RecordingTokenizer:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


@pytest.fixture
def fakes(monkeypatch, tmp_path):
    """Patch out network, Qwen3Model and tokenizer; write tiny weights to tmp_path."""
    downloads = []
    monkeypatch.setattr(
        model_mod, "download_qwen3_small", lambda **kw: downloads.append(kw)
    )
    monkeypatch.setattr(model_mod, "Qwen3Model", TinyModel)
    monkeypatch.setattr(model_mod, "Qwen3Tokenizer", RecordingTokenizer)

    torch.manual_seed(0)
    weights = TinyModel(None).state_dict()
    for kind in ("base", "reasoning"):
        torch.save(weights, tmp_path / f"qwen3-0.6B-{kind}.pth")
    return downloads, weights, tmp_path


def test_unknown_model_raises_before_downloading(fakes):
    downloads, _, tmp_path = fakes
    with pytest.raises(ValueError, match="nope"):
        load_model_and_tokenizer("nope", CPU, model_dir=tmp_path)
    assert downloads == []


@pytest.mark.parametrize("kind", ["base", "reasoning"])
def test_downloads_into_model_dir(fakes, kind):
    downloads, _, tmp_path = fakes
    load_model_and_tokenizer(kind, CPU, model_dir=tmp_path)
    assert downloads == [{"kind": kind, "tokenizer_only": False, "out_dir": tmp_path}]


@pytest.mark.parametrize("kind", ["base", "reasoning"])
def test_loads_matching_weights_into_06b_config(fakes, kind):
    _, weights, tmp_path = fakes
    model, _ = load_model_and_tokenizer(kind, CPU, model_dir=tmp_path)
    assert model.cfg is QWEN_CONFIG_06_B
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, weights[name])


def test_base_uses_plain_tokenizer(fakes):
    _, _, tmp_path = fakes
    _, tokenizer = load_model_and_tokenizer("base", CPU, model_dir=tmp_path)
    assert tokenizer.kwargs == {"tokenizer_file_path": tmp_path / "tokenizer-base.json"}


def test_reasoning_uses_chat_template_with_thinking(fakes):
    _, _, tmp_path = fakes
    _, tokenizer = load_model_and_tokenizer("reasoning", CPU, model_dir=tmp_path)
    assert tokenizer.kwargs == {
        "tokenizer_file_path": tmp_path / "tokenizer-reasoning.json",
        "apply_chat_template": True,
        "add_generation_prompt": True,
        "add_thinking": True,
    }


def test_load_reasoning_tokenizer_downloads_tokenizer_only(fakes):
    downloads, _, tmp_path = fakes
    tokenizer = load_reasoning_tokenizer(model_dir=tmp_path)
    assert downloads == [
        {"kind": "reasoning", "tokenizer_only": True, "out_dir": tmp_path}
    ]
    assert tokenizer.kwargs == {
        "tokenizer_file_path": tmp_path / "tokenizer-reasoning.json",
        "apply_chat_template": True,
        "add_generation_prompt": True,
        "add_thinking": True,
    }


def test_no_compile_by_default(fakes):
    _, _, tmp_path = fakes
    model, _ = load_model_and_tokenizer("base", CPU, model_dir=tmp_path)
    assert isinstance(model, TinyModel)


def test_compile_wraps_model_and_sets_dynamo_guard(fakes, monkeypatch):
    _, _, tmp_path = fakes
    # monkeypatch restores the global flag so other tests see the default.
    monkeypatch.setattr(torch._dynamo.config, "allow_unspec_int_on_nn_module", False)
    model, _ = load_model_and_tokenizer(
        "base", CPU, use_compile=True, model_dir=tmp_path
    )
    assert isinstance(model, torch._dynamo.eval_frame.OptimizedModule)
    assert isinstance(model._orig_mod, TinyModel)
    assert torch._dynamo.config.allow_unspec_int_on_nn_module is True


@pytest.mark.skipif(
    not (MODEL_DIR / "qwen3-0.6B-base.pth").exists(),
    reason="needs weights: uv run python scripts/download_qwen3.py base",
)
def test_real_base_weights_and_tokenizer_load(monkeypatch):
    # Real files, but no network: catches wrong filenames or a config/weights mismatch.
    monkeypatch.setattr(model_mod, "download_qwen3_small", lambda **kw: None)
    model, tokenizer = load_model_and_tokenizer("base", CPU)
    assert tokenizer.decode(tokenizer.encode("Hello world")) == "Hello world"
    assert next(model.parameters()).device == CPU
