import math

import pytest
import torch

from spark_reason.probabilities import (
    calc_next_token_logprobas,
    calc_next_token_probas,
)


class FakeTokenizer:
    def __init__(self, token_ids: list[int]):
        self._token_ids = token_ids

    def encode(self, prompt: str) -> list[int]:
        return list(self._token_ids)


class FixedLogitsModel(torch.nn.Module):
    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self._logits = logits

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        seq_len = token_ids.shape[1]
        return self._logits[:seq_len].unsqueeze(0)


LOGITS_3X5 = torch.tensor(
    [
        [2.0, 1.0, 0.0, 3.0, -1.0],
        [-1.0, 0.5, 1.0, 0.0, 2.0],
        [0.3, -0.2, 2.0, 1.0, 0.0],
    ],
    dtype=torch.float32,
)


def test_shapes_and_values_match_softmax_shift():
    tokenizer = FakeTokenizer([2, 1, 3])
    model = FixedLogitsModel(LOGITS_3X5)

    probas, joint = calc_next_token_probas(model, tokenizer, "Some example text", "cpu")

    expected_p0 = torch.softmax(LOGITS_3X5[0], dim=-1)[1]
    expected_p1 = torch.softmax(LOGITS_3X5[1], dim=-1)[3]
    expected = torch.stack([expected_p0, expected_p1])

    assert probas.shape == (2,)
    assert joint.shape == ()
    assert torch.allclose(probas, expected)
    assert joint.item() == pytest.approx((expected_p0 * expected_p1).item())


def test_bfloat16_logits_are_computed_in_float32():
    tokenizer = FakeTokenizer([2, 1, 3])
    model_f32 = FixedLogitsModel(LOGITS_3X5)
    model_bf16 = FixedLogitsModel(LOGITS_3X5.to(torch.bfloat16))

    probas_f32, joint_f32 = calc_next_token_probas(model_f32, tokenizer, "x", "cpu")
    probas_bf16, joint_bf16 = calc_next_token_probas(model_bf16, tokenizer, "x", "cpu")

    assert probas_bf16.dtype == torch.float32
    assert joint_bf16.dtype == torch.float32
    assert torch.allclose(probas_bf16, probas_f32, atol=1e-2)
    assert torch.allclose(joint_bf16, joint_f32, atol=1e-3)


def test_confident_sequence_beats_unlikely_sequence():
    # Row 0 prefers token 3; row 1 prefers token 4 over token 0.
    tokenizer_good = FakeTokenizer([2, 3, 4])
    tokenizer_bad = FakeTokenizer([2, 3, 0])
    model = FixedLogitsModel(LOGITS_3X5)

    _, joint_good = calc_next_token_probas(model, tokenizer_good, "good", "cpu")
    _, joint_bad = calc_next_token_probas(model, tokenizer_bad, "bad", "cpu")

    assert joint_good > joint_bad


def test_joint_shrinks_as_sequence_grows():
    logits = torch.zeros(10, 4, dtype=torch.float32)  # uniform 0.25 per token
    model = FixedLogitsModel(logits)

    _, joint_short = calc_next_token_probas(model, FakeTokenizer([0, 1, 2]), "short", "cpu")
    _, joint_long = calc_next_token_probas(
        model, FakeTokenizer([0, 1, 2, 3, 0, 1, 2, 3]), "long", "cpu"
    )

    assert joint_short.item() == pytest.approx(0.25**2)
    assert joint_long.item() == pytest.approx(0.25**7)
    assert joint_long < joint_short


def test_single_token_prompt_returns_empty_probas():
    tokenizer = FakeTokenizer([2])
    model = FixedLogitsModel(LOGITS_3X5)

    probas, joint = calc_next_token_probas(model, tokenizer, "one", "cpu")

    assert probas.shape == (0,)
    assert joint.item() == pytest.approx(1.0)


# --- calc_next_token_logprobas ---


def test_exp_of_logprobas_matches_probas():
    tokenizer = FakeTokenizer([2, 1, 3])
    model = FixedLogitsModel(LOGITS_3X5)

    probas, joint_proba = calc_next_token_probas(model, tokenizer, "short", "cpu")
    logprobas, joint_log = calc_next_token_logprobas(model, tokenizer, "short", "cpu")

    assert logprobas.shape == (2,)
    assert joint_log.shape == ()
    assert torch.allclose(torch.exp(logprobas), probas)
    assert torch.exp(joint_log).item() == pytest.approx(joint_proba.item())


def test_logprobas_bfloat16_logits_computed_in_float32():
    tokenizer = FakeTokenizer([2, 1, 3])
    model_f32 = FixedLogitsModel(LOGITS_3X5)
    model_bf16 = FixedLogitsModel(LOGITS_3X5.to(torch.bfloat16))

    lp_f32, joint_f32 = calc_next_token_logprobas(model_f32, tokenizer, "x", "cpu")
    lp_bf16, joint_bf16 = calc_next_token_logprobas(model_bf16, tokenizer, "x", "cpu")

    assert lp_bf16.dtype == torch.float32
    assert joint_bf16.dtype == torch.float32
    assert torch.allclose(lp_bf16, lp_f32, atol=2e-2)
    assert torch.allclose(joint_bf16, joint_f32, atol=2e-2)


def test_logprobas_avoid_underflow_on_long_sequence():
    n_tokens = 200
    logits = torch.zeros(n_tokens, 4, dtype=torch.float32)  # uniform 0.25 per token
    model = FixedLogitsModel(logits)
    tokenizer = FakeTokenizer([0] * n_tokens)

    _, joint_proba = calc_next_token_probas(model, tokenizer, "long", "cpu")
    _, joint_log = calc_next_token_logprobas(model, tokenizer, "long", "cpu")

    assert joint_proba.item() == 0.0
    assert joint_log.item() == pytest.approx((n_tokens - 1) * math.log(0.25))


def test_single_token_prompt_returns_empty_logprobas():
    tokenizer = FakeTokenizer([2])
    model = FixedLogitsModel(LOGITS_3X5)

    logprobas, joint = calc_next_token_logprobas(model, tokenizer, "one", "cpu")

    assert logprobas.shape == (0,)
    assert joint.item() == pytest.approx(0.0)
