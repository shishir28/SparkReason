import pytest
import torch
from reasoning_from_scratch.qwen3 import Qwen3Model

from spark_reason.generation import generate_text_basic_stream_cache
from spark_reason.sampling import (
    generate_text_top_p_stream_cache,
    scale_logits_by_temperature,
    top_p_filter,
)

LOGITS = torch.tensor([[1.0, 2.0, 4.0]])
PROBAS = torch.tensor([[0.10, 0.50, 0.15, 0.25]])  # unsorted on purpose


# --- scale_logits_by_temperature ---


@pytest.mark.parametrize(
    "temperature, expected",
    [(1.0, [[1.0, 2.0, 4.0]]), (0.5, [[2.0, 4.0, 8.0]]), (2.0, [[0.5, 1.0, 2.0]])],
)
def test_divides_logits_by_temperature(temperature, expected):
    scaled = scale_logits_by_temperature(LOGITS, temperature)
    assert torch.equal(scaled, torch.tensor(expected))


def top_proba(temperature):
    return torch.softmax(scale_logits_by_temperature(LOGITS, temperature), -1).max()


def test_low_temperature_sharpens_high_temperature_flattens():
    assert top_proba(0.5) > top_proba(1.0) > top_proba(2.0)


def test_keeps_greedy_choice():
    # Temperature changes how peaked the distribution is, never which token is top.
    logits = torch.randn(2, 50, generator=torch.Generator().manual_seed(0))
    scaled = scale_logits_by_temperature(logits, 0.7)
    assert torch.equal(scaled.argmax(-1), logits.argmax(-1))


def test_preserves_shape_and_dtype():
    # Qwen3 runs in bfloat16; scaling must not upcast.
    logits = torch.ones(2, 3, 50, dtype=torch.bfloat16)
    scaled = scale_logits_by_temperature(logits, 0.7)
    assert scaled.shape == logits.shape
    assert scaled.dtype == torch.bfloat16


def test_does_not_modify_input_in_place():
    logits = LOGITS.clone()
    scale_logits_by_temperature(logits, 0.5)
    assert torch.equal(logits, LOGITS)


@pytest.mark.parametrize("temperature", [0, 0.0, -1.0])
def test_non_positive_temperature_raises(temperature):
    with pytest.raises(ValueError, match="positive"):
        scale_logits_by_temperature(LOGITS, temperature)


# --- top_p_filter ---


@pytest.mark.parametrize(
    "top_p, expected",
    [
        (0.0, [[0, 1, 0, 0]]),  # the top token always survives
        (0.4, [[0, 1, 0, 0]]),
        (0.7, [[0, 2 / 3, 0, 1 / 3]]),  # the token that crosses top_p is kept
        (0.8, [[0, 5 / 9, 1.5 / 9, 2.5 / 9]]),
    ],
)
def test_top_p_keeps_smallest_nucleus_in_vocab_order(top_p, expected):
    filtered = top_p_filter(PROBAS, top_p)
    torch.testing.assert_close(filtered, torch.tensor(expected, dtype=torch.float32))


@pytest.mark.parametrize("top_p", [None, 1.0, 1.5])
def test_top_p_disabled_returns_probas_unchanged(top_p):
    # Running the filter at 1.0 would drop tail tokens once cumsum rounds up to 1.
    assert top_p_filter(PROBAS, top_p) is PROBAS


def test_top_p_applies_cutoff_per_row():
    probas = torch.cat([PROBAS, torch.tensor([[0.01, 0.01, 0.01, 0.97]])])
    expected = torch.tensor([[0, 2 / 3, 0, 1 / 3], [0, 0, 0, 1]])
    torch.testing.assert_close(top_p_filter(probas, 0.7), expected)


def test_top_p_does_not_modify_input_in_place():
    probas = PROBAS.clone()
    top_p_filter(probas, 0.7)
    assert torch.equal(probas, PROBAS)


# --- generate_text_top_p_stream_cache ---


class FixedModel(torch.nn.Module):
    """Stand-in LLM: predicts PROBAS at every step."""

    cfg = {"n_layers": 1}

    def reset_kv_cache(self):
        pass

    def forward(self, token_ids, cache=None):
        return PROBAS.log().expand(*token_ids.shape, -1)


def sample(max_new_tokens, seed=0, **kwargs):
    torch.manual_seed(seed)
    prompt = torch.tensor([[0]])
    stream = generate_text_top_p_stream_cache(
        FixedModel(), prompt, max_new_tokens, **kwargs
    )
    return [t.item() for t in stream]


@pytest.mark.parametrize("temperature", [None, 0.0])
def test_generate_without_temperature_matches_greedy_on_qwen3(temperature):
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
    greedy = list(generate_text_basic_stream_cache(model, prompt, 20))
    tokens = list(
        generate_text_top_p_stream_cache(model, prompt, 20, temperature=temperature)
    )
    assert torch.equal(torch.cat(tokens), torch.cat(greedy))


@pytest.mark.parametrize("temperature, top_p", [(1.0, None), (0.5, None), (1.0, 0.7)])
def test_generate_samples_expected_distribution(temperature, top_p):
    counts = torch.bincount(
        torch.tensor(sample(5000, temperature=temperature, top_p=top_p)), minlength=4
    )
    expected = PROBAS[0] ** (1 / temperature)
    if top_p is not None:
        expected = expected * torch.tensor([0, 1, 0, 1])  # nucleus at top_p=0.7
        assert counts[0] == counts[2] == 0
    expected = expected / expected.sum()
    torch.testing.assert_close(counts / 5000, expected, atol=0.03, rtol=0)


def test_generate_same_seed_repeats_and_different_seed_varies():
    first = sample(50, seed=1, temperature=1.0)
    assert sample(50, seed=1, temperature=1.0) == first
    assert sample(50, seed=2, temperature=1.0) != first


def test_generate_stops_at_eos_without_yielding_it():
    full = sample(50, temperature=1.0)
    stopped = sample(50, temperature=1.0, eos_token_id=3)
    assert 3 in full
    assert stopped == full[: full.index(3)]


def test_generate_zero_max_new_tokens_yields_nothing():
    assert sample(0, temperature=1.0) == []
