import math

import pytest
import torch

from spark_reason.logprob_scoring import avg_logprob_answer


class FakeTokenizer:
    def __init__(self, mapping: dict[str, list[int]]):
        self._mapping = mapping

    def encode(self, text: str) -> list[int]:
        return list(self._mapping[text])


class FixedLogitsModel(torch.nn.Module):
    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self._logits = logits

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        seq_len = token_ids.shape[1]
        return self._logits[:seq_len].unsqueeze(0)


LOGITS_4X5 = torch.tensor(
    [
        [2.0, 1.0, 0.0, 3.0, -1.0],  # predicts prompt[1] (ignored)
        [-1.0, 0.5, 1.0, 0.0, 2.0],  # last prompt pos: predicts answer[0]
        [0.3, -0.2, 2.0, 1.0, 0.0],  # predicts answer[1]
        [0.1, 0.2, 0.3, 0.4, 0.5],   # unused final position
    ],
    dtype=torch.float32,
)


def test_scores_only_answer_tokens_with_mean():
    tokenizer = FakeTokenizer({"prompt": [0, 1], "ans": [2, 3]})
    model = FixedLogitsModel(LOGITS_4X5)

    score = avg_logprob_answer(model, tokenizer, "prompt", "ans", device="cpu")

    lp0 = torch.log_softmax(LOGITS_4X5[1], dim=-1)[2]
    lp1 = torch.log_softmax(LOGITS_4X5[2], dim=-1)[3]
    expected = ((lp0 + lp1) / 2).item()

    assert float(score) == pytest.approx(expected)
    assert float(score) <= 0.0


def test_bfloat16_logits_match_float32():
    tokenizer = FakeTokenizer({"prompt": [0, 1], "ans": [2, 3]})
    score_f32 = avg_logprob_answer(
        FixedLogitsModel(LOGITS_4X5), tokenizer, "prompt", "ans", device="cpu"
    )
    score_bf16 = avg_logprob_answer(
        FixedLogitsModel(LOGITS_4X5.to(torch.bfloat16)),
        tokenizer,
        "prompt",
        "ans",
        device="cpu",
    )

    assert float(score_bf16) == pytest.approx(float(score_f32), abs=2e-2)


def test_confident_answer_beats_unlikely_answer():
    tokenizer = FakeTokenizer({"prompt": [0, 1], "good": [4, 2], "bad": [0, 1]})
    model = FixedLogitsModel(LOGITS_4X5)

    score_good = avg_logprob_answer(model, tokenizer, "prompt", "good", device="cpu")
    score_bad = avg_logprob_answer(model, tokenizer, "prompt", "bad", device="cpu")

    assert float(score_good) > float(score_bad)


def test_mean_does_not_penalize_longer_answer():
    logits = torch.zeros(10, 4, dtype=torch.float32)  # uniform log(0.25)
    model = FixedLogitsModel(logits)
    tokenizer = FakeTokenizer(
        {"prompt": [0, 1], "short": [2, 3], "long": [2, 3, 2, 3, 2, 3]}
    )

    score_short = avg_logprob_answer(model, tokenizer, "prompt", "short", device="cpu")
    score_long = avg_logprob_answer(model, tokenizer, "prompt", "long", device="cpu")

    assert float(score_short) == pytest.approx(math.log(0.25))
    assert float(score_long) == pytest.approx(math.log(0.25))
