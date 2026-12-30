import pytest
import torch

import spark_reason.grpo_improvements as gi
from spark_reason.grpo import compute_advantages
from spark_reason.grpo_improvements import (
    compute_clipped_pg_loss,
    compute_grpo_loss_with_kl,
    make_ref_model,
)


# --- compute_clipped_pg_loss ---


def test_clipped_pg_loss_matches_book_worked_example():
    rewards = torch.tensor([1.0, 1.0, 0.0, 0.0])
    new_logps = torch.tensor([-7.9243, -20.1546, -16.6130, -23.3677])
    old_logps = torch.tensor([-10.9243, -20.3546, -14.6130, -23.3677])
    advantages = compute_advantages(rewards)

    loss, policy_ratio = compute_clipped_pg_loss(
        new_logps, old_logps, advantages, clip_eps=10.0
    )

    assert loss.item() == pytest.approx(-2.3998, abs=1e-4)
    assert policy_ratio.item() == pytest.approx(5.6106, abs=1e-4)


def test_clipped_pg_loss_identical_policies_gives_unit_ratio():
    logps = torch.tensor([-5.0, -6.0, -7.0, -8.0])
    advantages = torch.tensor([1.0, -1.0, 0.5, -0.5])

    loss, policy_ratio = compute_clipped_pg_loss(
        logps, logps, advantages, clip_eps=0.2
    )

    assert policy_ratio.item() == pytest.approx(1.0)
    assert loss.item() == pytest.approx(-advantages.mean().item())


def test_clipped_pg_loss_caps_large_positive_ratio():
    # Ratio is exp(3) ~= 20.09; tight clip_eps=0.2 caps it at 1.2 for positive adv.
    old_logps = torch.tensor([-10.0])
    new_logps = torch.tensor([-7.0])
    advantages = torch.tensor([1.0])

    loss, _ = compute_clipped_pg_loss(
        new_logps, old_logps, advantages, clip_eps=0.2
    )

    assert loss.item() == pytest.approx(-1.2)


def test_clipped_pg_loss_flows_grad_to_new_logps_only():
    old_logps = torch.tensor([-5.0, -6.0])
    new_logps = torch.tensor([-4.9, -6.1], requires_grad=True)
    advantages = torch.tensor([1.0, -1.0], requires_grad=True)

    loss, _ = compute_clipped_pg_loss(
        new_logps, old_logps, advantages, clip_eps=0.5
    )
    loss.backward()

    assert new_logps.grad is not None
    assert new_logps.grad.abs().sum().item() > 0.0
    assert advantages.grad is None


# --- make_ref_model ---


def test_make_ref_model_returns_frozen_eval_copy():
    model = torch.nn.Linear(4, 2)
    model.train()

    ref_model = make_ref_model(model, device="cpu")

    assert ref_model is not model
    assert not ref_model.training
    assert all(not p.requires_grad for p in ref_model.parameters())
    assert all(p.requires_grad for p in model.parameters())


def test_make_ref_model_is_independent_of_weight_updates():
    model = torch.nn.Linear(4, 2)
    ref_model = make_ref_model(model, device="cpu")

    with torch.no_grad():
        model.weight.add_(1.0)

    assert not torch.allclose(model.weight, ref_model.weight)


# --- compute_grpo_loss_with_kl ---


class TinyLogitsModel(torch.nn.Module):
    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self.logits = torch.nn.Parameter(logits.clone())

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.logits[: token_ids.shape[1]].unsqueeze(0)


LOGITS_4X4 = torch.tensor(
    [
        [2.0, 1.0, 0.0, 3.0],
        [-1.0, 0.5, 1.0, 0.0],
        [0.3, -0.2, 2.0, 1.0],
        [0.1, 0.2, 0.3, 0.4],
    ],
    dtype=torch.float32,
)


def _mock_rollouts(monkeypatch):
    rollouts = iter(
        [
            (torch.tensor([0, 1, 2, 3]), 2, r"\boxed{42}"),
            (torch.tensor([0, 1, 3, 2]), 2, r"\boxed{99}"),
        ]
    )
    monkeypatch.setattr(gi, "sample_response", lambda **kwargs: next(rollouts))


def test_grpo_loss_with_kl_identical_models_gives_zero_kl(monkeypatch):
    model = TinyLogitsModel(LOGITS_4X4)
    model.train()
    ref_model = make_ref_model(model, device="cpu")
    _mock_rollouts(monkeypatch)

    stats = compute_grpo_loss_with_kl(
        model=model,
        ref_model=ref_model,
        tokenizer=None,
        example={"problem": "Q", "answer": "42"},
        device="cpu",
        num_rollouts=2,
        kl_coeff=0.05,
    )

    assert stats["kl_loss"] == pytest.approx(0.0, abs=1e-6)
    assert stats["loss"] == pytest.approx(stats["pg_loss"], abs=1e-6)
    assert stats["rewards"] == [1.0, 0.0]
    assert len(stats["samples"]) == 2
    assert stats["samples"][0]["gen_len"] == 2
    assert model.training and not ref_model.training

    stats["loss_tensor"].backward()
    assert model.logits.grad is not None
    assert ref_model.logits.grad is None


def test_grpo_loss_with_kl_diverged_model_adds_kl_term(monkeypatch):
    model = TinyLogitsModel(LOGITS_4X4)
    ref_model = make_ref_model(model, device="cpu")
    with torch.no_grad():
        model.logits[1] += torch.tensor([0.0, 0.0, 1.0, -1.0])
    _mock_rollouts(monkeypatch)

    stats = compute_grpo_loss_with_kl(
        model=model,
        ref_model=ref_model,
        tokenizer=None,
        example={"problem": "Q", "answer": "42"},
        device="cpu",
        num_rollouts=2,
        kl_coeff=0.05,
    )

    assert stats["kl_loss"] != 0.0
    assert stats["loss"] == pytest.approx(
        stats["pg_loss"] + stats["kl_loss"], abs=1e-5
    )


def test_grpo_loss_with_kl_disabled_allows_none_ref_model(monkeypatch):
    model = TinyLogitsModel(LOGITS_4X4)
    _mock_rollouts(monkeypatch)

    stats = compute_grpo_loss_with_kl(
        model=model,
        ref_model=None,
        tokenizer=None,
        example={"problem": "Q", "answer": "42"},
        device="cpu",
        num_rollouts=2,
        kl_coeff=0.0,
    )

    assert stats["kl_loss"] == pytest.approx(0.0)
    assert stats["loss"] == pytest.approx(stats["pg_loss"])


def test_grpo_loss_with_kl_validates_args():
    model = TinyLogitsModel(LOGITS_4X4)

    with pytest.raises(ValueError, match="ref_model"):
        compute_grpo_loss_with_kl(
            model, None, None, {"problem": "Q", "answer": "1"}, "cpu", kl_coeff=0.02
        )

    with pytest.raises(ValueError, match="num_rollouts"):
        compute_grpo_loss_with_kl(
            model, None, None, {"problem": "Q", "answer": "1"}, "cpu", num_rollouts=1, kl_coeff=0.0
        )
