import pytest
import torch
from reasoning_from_scratch.qwen3 import KVCache, Qwen3Model

from spark_reason.generation import (
    generate_stats,
    generate_text_basic_stream,
    generate_text_basic_stream_cache,
    generate_text_stream_concat,
    generate_text_stream_concat_flex,
)

VOCAB = 10
BOTH = pytest.mark.parametrize(
    "generate_fn", [generate_text_basic_stream, generate_text_basic_stream_cache]
)


class CountingModel(torch.nn.Module):
    """Stand-in LLM: predicts token id == total sequence length so far (mod VOCAB).

    With a cache it tracks position itself, like Qwen3Model.current_pos, so cached and
    uncached generation must produce the same tokens.
    """

    cfg = {"n_layers": 2}

    def __init__(self):
        super().__init__()
        self.seen_lengths = []
        self.grad_enabled = []
        self.caches = []
        self.current_pos = 0

    def reset_kv_cache(self):
        self.current_pos = 0

    def forward(self, token_ids, cache=None):
        batch, seq_len = token_ids.shape
        self.seen_lengths.append(seq_len)
        self.grad_enabled.append(torch.is_grad_enabled())
        self.caches.append(cache)
        if cache is not None:
            self.current_pos += seq_len
        total_len = self.current_pos if cache is not None else seq_len
        logits = torch.zeros(batch, seq_len, VOCAB)
        logits[:, -1, total_len % VOCAB] = 1.0
        return logits


def generate(generate_fn, model, prompt, max_new_tokens, eos_token_id=None):
    return [t.item() for t in generate_fn(model, prompt, max_new_tokens, eos_token_id)]


# --- Behaviour shared by both generators ---


@BOTH
def test_greedy_picks_argmax_and_excludes_prompt(generate_fn):
    tokens = generate(generate_fn, CountingModel(), torch.tensor([[7, 7]]), 4)
    assert tokens == [2, 3, 4, 5]


@BOTH
def test_yields_one_token_per_step_with_shape_1x1(generate_fn):
    tokens = list(generate_fn(CountingModel(), torch.tensor([[0]]), 3))
    assert [t.shape for t in tokens] == [torch.Size([1, 1])] * 3


@BOTH
def test_stops_at_eos_without_yielding_it(generate_fn):
    tokens = generate(
        generate_fn, CountingModel(), torch.tensor([[0]]), 10, eos_token_id=4
    )
    assert tokens == [1, 2, 3]


@BOTH
def test_eos_none_runs_to_max_new_tokens(generate_fn):
    assert len(generate(generate_fn, CountingModel(), torch.tensor([[0]]), 5)) == 5


@BOTH
def test_zero_max_new_tokens_yields_nothing(generate_fn):
    assert generate(generate_fn, CountingModel(), torch.tensor([[0]]), 0) == []


@BOTH
def test_puts_model_in_eval_mode_without_grad(generate_fn):
    model = CountingModel().train()
    generate(generate_fn, model, torch.tensor([[0]]), 2)
    assert not model.training
    assert not any(model.grad_enabled)


# --- Uncached generator ---


def test_uncached_feeds_growing_sequence_back_into_model():
    model = CountingModel()
    generate(generate_text_basic_stream, model, torch.tensor([[0, 0, 0]]), 3)
    assert model.seen_lengths == [3, 4, 5]


# --- Cached generator ---


def test_cached_feeds_prompt_once_then_one_token_per_step():
    model = CountingModel()
    generate(generate_text_basic_stream_cache, model, torch.tensor([[0, 0, 0]]), 3)
    assert model.seen_lengths[0] == 3
    assert model.seen_lengths[1:] and all(n == 1 for n in model.seen_lengths[1:])


def test_cached_reuses_one_kv_cache_sized_to_model_layers():
    model = CountingModel()
    generate(generate_text_basic_stream_cache, model, torch.tensor([[0]]), 3)
    first = model.caches[0]
    assert isinstance(first, KVCache)
    assert len(first.get_all()) == model.cfg["n_layers"]
    assert all(c is first for c in model.caches)


def test_cached_resets_position_between_calls():
    model = CountingModel()
    first = generate(generate_text_basic_stream_cache, model, torch.tensor([[0]]), 3)
    second = generate(generate_text_basic_stream_cache, model, torch.tensor([[0]]), 3)
    assert first == second


def test_cached_matches_uncached_on_real_qwen3_architecture():
    # Tiny randomly initialised Qwen3Model: exercises real KV-cache code, no weights.
    torch.manual_seed(0)
    cfg = {
        "vocab_size": 50,
        "context_length": 64,
        "emb_dim": 32,
        "n_heads": 4,
        "n_layers": 2,
        "hidden_dim": 64,
        "head_dim": 8,
        "qk_norm": True,
        "n_kv_groups": 2,
        "rope_base": 10_000.0,
        "dtype": torch.float32,
    }
    model = Qwen3Model(cfg)
    prompt = torch.randint(0, cfg["vocab_size"], (1, 5))
    uncached = generate(generate_text_basic_stream, model, prompt, 20)
    cached = generate(generate_text_basic_stream_cache, model, prompt, 20)
    assert cached == uncached


# --- Prompt-to-string wrapper ---


class DigitTokenizer:
    """Stand-in tokenizer: one token per character, ids rendered as space-separated."""

    eos_token_id = None

    def encode(self, text):
        return [7] * len(text)

    def decode(self, ids):
        # Real tokenizers want plain ints; tensors here would hide a missing .item().
        assert all(type(i) is int for i in ids), ids
        return " ".join(map(str, ids))


BOTH_CONCAT = pytest.mark.parametrize(
    "concat_fn", [generate_text_stream_concat, generate_text_stream_concat_flex]
)


def concat(concat_fn, prompt, max_new_tokens, verbose=False, eos_token_id=None):
    tokenizer = DigitTokenizer()
    tokenizer.eos_token_id = eos_token_id
    return concat_fn(CountingModel(), tokenizer, prompt, "cpu", max_new_tokens, verbose)


@BOTH_CONCAT
def test_concat_returns_decoded_generation_without_prompt(concat_fn):
    assert concat(concat_fn, "ab", 4) == "2 3 4 5"


@BOTH_CONCAT
def test_concat_stops_at_tokenizer_eos(concat_fn):
    assert concat(concat_fn, "ab", 10, eos_token_id=4) == "2 3"


@BOTH_CONCAT
def test_concat_streams_tokens_only_when_verbose(concat_fn, capsys):
    concat(concat_fn, "ab", 3)
    assert capsys.readouterr().out == ""
    concat(concat_fn, "ab", 3, verbose=True)
    assert capsys.readouterr().out == "234"


@BOTH_CONCAT
def test_concat_zero_max_new_tokens_returns_empty_string(concat_fn, capsys):
    assert concat(concat_fn, "ab", 0, verbose=True) == ""
    assert capsys.readouterr().out == ""


def test_concat_flex_defaults_to_cached_generator():
    model = CountingModel()
    out = generate_text_stream_concat_flex(
        model, DigitTokenizer(), "abc", "cpu", max_new_tokens=3
    )
    assert out == "3 4 5"
    assert isinstance(model.caches[0], KVCache)
    assert model.seen_lengths[0] == 3
    assert model.seen_lengths[1:] and all(n == 1 for n in model.seen_lengths[1:])


def test_concat_flex_uses_custom_generate_func():
    model = CountingModel()
    out = generate_text_stream_concat_flex(
        model,
        DigitTokenizer(),
        "abc",
        "cpu",
        max_new_tokens=3,
        generate_func=generate_text_basic_stream,
    )
    assert out == "3 4 5"
    assert all(c is None for c in model.caches)
    assert model.seen_lengths == [3, 4, 5]


def test_concat_flex_forwards_arguments_and_kwargs(capsys):
    captured = {}

    def fake_generator(**kwargs):
        captured.update(kwargs)
        for token_id in (1, 9):
            yield torch.tensor([[token_id]])

    model = CountingModel()
    tokenizer = DigitTokenizer()
    tokenizer.eos_token_id = 42

    out = generate_text_stream_concat_flex(
        model,
        tokenizer,
        "ab",
        "cpu",
        max_new_tokens=5,
        verbose=True,
        generate_func=fake_generator,
        temperature=0.8,
        top_p=0.9,
    )

    assert out == "1 9"
    assert capsys.readouterr().out == "19"
    assert set(captured) == {
        "model",
        "token_ids",
        "max_new_tokens",
        "eos_token_id",
        "temperature",
        "top_p",
    }
    assert captured["model"] is model
    assert torch.equal(captured["token_ids"], torch.tensor([[7, 7]]))
    assert captured["token_ids"].device == torch.device("cpu")
    assert captured["max_new_tokens"] == 5
    assert captured["eos_token_id"] == 42
    assert captured["temperature"] == 0.8
    assert captured["top_p"] == 0.9


# --- Stats ---


def test_stats_reports_time_and_throughput(capsys):
    generate_stats(torch.tensor([[1, 2, 3, 4]]), None, start_time=1.0, end_time=3.0)
    out = capsys.readouterr().out
    assert "Elapsed time: 2.00 seconds" in out
    assert "Tokens generated: 4" in out
    assert "Tokens per second: 2.00" in out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_stats_reports_and_resets_cuda_peak_memory(capsys):
    big = torch.empty(256 * 1024**2, dtype=torch.uint8, device="cuda")  # 0.25 GB
    del big
    output = torch.tensor([[1]], device="cuda")  # keep alive so allocation is stable
    generate_stats(output, None, 0.0, 1.0)
    assert "Peak memory allocated on CUDA: 0.25 GB" in capsys.readouterr().out
    # After the reset, the peak drops back to what is currently allocated.
    assert torch.cuda.max_memory_allocated() == torch.cuda.memory_allocated()
