import pytest
import torch

import spark_reason.format_reward as fr
from spark_reason.format_reward import (
    END_THINK_TOKEN_ID,
    THINK_TOKEN_ID,
    compute_grpo_loss_plus_format_reward,
    render_prompt_with_think_tokens,
    reward_format,
)


# --- render_prompt_with_think_tokens ---


def test_render_prompt_with_think_tokens_structure():
    rendered = render_prompt_with_think_tokens("What is 2 + 2?")
    assert "<think>" in rendered
    assert "</think>" in rendered
    assert r"\boxed{ANSWER}" in rendered
    assert "What is 2 + 2?" in rendered
    assert rendered.endswith("Answer:")


# --- reward_format ---


def test_reward_format_valid_order_returns_one():
    token_ids = torch.tensor([10, 20, THINK_TOKEN_ID, 30, END_THINK_TOKEN_ID, 40])
    assert reward_format(token_ids, prompt_len=2) == 1.0


def test_reward_format_reversed_order_returns_zero():
    token_ids = torch.tensor([10, 20, END_THINK_TOKEN_ID, 30, THINK_TOKEN_ID, 40])
    assert reward_format(token_ids, prompt_len=2) == 0.0


@pytest.mark.parametrize(
    "generated",
    [
        [THINK_TOKEN_ID, 30],      # missing </think>
        [30, END_THINK_TOKEN_ID],  # missing <think>
        [30, 40],                  # missing both
        [],                        # empty generation
    ],
)
def test_reward_format_missing_tags_returns_zero(generated):
    token_ids = torch.tensor([10, 20] + generated, dtype=torch.long)
    assert reward_format(token_ids, prompt_len=2) == 0.0


def test_reward_format_ignores_tags_in_prompt():
    token_ids = torch.tensor([THINK_TOKEN_ID, END_THINK_TOKEN_ID, 30, 40])
    assert reward_format(token_ids, prompt_len=2) == 0.0


# --- compute_grpo_loss_plus_format_reward ---


class TinyLogitsModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(
            torch.randn(6, 5, generator=torch.Generator().manual_seed(0))
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.logits[: token_ids.shape[1]].unsqueeze(0)


def test_grpo_loss_plus_format_reward_combines_rewards_and_backprops(monkeypatch):
    seen_prompts = []
    rollouts = iter(
        [
            # Correct + valid think tags (2 before 3) -> 1.0 + 0.5*1.0 = 1.5
            (torch.tensor([0, 1, 2, 4, 3, 1]), 2, r"\boxed{42}"),
            # Wrong + valid think tags -> 0.0 + 0.5*1.0 = 0.5
            (torch.tensor([0, 1, 2, 4, 3, 1]), 2, r"\boxed{99}"),
            # Wrong + no think tags -> 0.0
            (torch.tensor([0, 1, 4, 4, 1, 1]), 2, r"\boxed{99}"),
        ]
    )

    def fake_sample(**kwargs):
        seen_prompts.append(kwargs["prompt"])
        return next(rollouts)

    monkeypatch.setattr(fr, "sample_response", fake_sample)

    model = TinyLogitsModel()
    model.train()
    stats = compute_grpo_loss_plus_format_reward(
        model=model,
        tokenizer=None,
        example={"problem": "Find x", "answer": "42"},
        device="cpu",
        num_rollouts=3,
        format_reward_weight=0.5,
        start_think_id=2,
        end_think_id=3,
    )

    assert all("<think>" in p and "</think>" in p for p in seen_prompts)
    assert stats["rewards"] == pytest.approx([1.5, 0.5, 0.0])
    assert len(stats["samples"]) == 3
    assert stats["samples"][0]["gen_len"] == 4
    assert model.training

    stats["loss_tensor"].backward()
    assert model.logits.grad is not None
    assert model.logits.grad.abs().sum().item() > 0.0


def test_grpo_loss_plus_format_reward_validates_num_rollouts():
    model = TinyLogitsModel()
    with pytest.raises(ValueError, match="num_rollouts"):
        compute_grpo_loss_plus_format_reward(
            model, None, {"problem": "Q", "answer": "1"}, "cpu", num_rollouts=1
        )
