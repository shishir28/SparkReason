import pytest
import torch
from reasoning_from_scratch.qwen3 import Qwen3Model

import spark_reason.grpo as grpo_mod
from spark_reason.grpo import (
    append_csv_metrics,
    compute_advantages,
    compute_grpo_loss,
    save_checkpoint,
    train_rlvr_grpo,
)

# --- compute_advantages ---


def test_compute_advantages_mixed_rewards():
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])
    adv = compute_advantages(rewards)

    assert adv.shape == (4,)
    assert adv[0] > 0 and adv[2] > 0
    assert adv[1] < 0 and adv[3] < 0
    assert adv.mean().item() == pytest.approx(0.0, abs=1e-6)


def test_compute_advantages_identical_rewards_are_zero():
    for val in (0.0, 1.0):
        rewards = torch.tensor([val, val, val])
        adv = compute_advantages(rewards)
        assert torch.allclose(adv, torch.zeros_like(rewards))


def test_compute_advantages_exact_formula():
    rewards = torch.tensor([1.0, 0.0])
    eps = 1e-4
    expected = (rewards - rewards.mean()) / (rewards.std() + eps)
    torch.testing.assert_close(compute_advantages(rewards, eps=eps), expected)


# --- compute_grpo_loss ---


class DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.modes_seen = []

    def forward(self, x):
        return x


def test_compute_grpo_loss_requires_at_least_two_rollouts():
    with pytest.raises(AssertionError):
        compute_grpo_loss(
            model=DummyModel(),
            tokenizer=None,
            example={"problem": "1+1", "answer": "2"},
            device="cpu",
            num_rollouts=1,
        )


def test_compute_grpo_loss_values_gradients_and_restores_train_mode(monkeypatch):
    model = DummyModel()
    model.train()

    rollout_outputs = [
        (torch.tensor([0, 1, 2, 3]), 2, r"Answer: \boxed{2}"),
        (torch.tensor([0, 1, 4]), 2, r"Answer: \boxed{5}"),
    ]
    call_idx = {"i": 0}

    def fake_sample_response(**kwargs):
        model.modes_seen.append(model.training)
        out = rollout_outputs[call_idx["i"]]
        call_idx["i"] += 1
        return out

    def fake_sequence_logprob(m, token_ids, prompt_len):
        # Differentiable stand-in: -1.0 * weight for len=2, -2.0 * weight for len=1
        scale = -1.0 if token_ids.numel() == 4 else -2.0
        return scale * m.weight

    monkeypatch.setattr(grpo_mod, "sample_response", fake_sample_response)
    monkeypatch.setattr(grpo_mod, "sequence_logprob", fake_sequence_logprob)

    stats = compute_grpo_loss(
        model=model,
        tokenizer=None,
        example={"problem": "What is 1+1?", "answer": "2"},
        device="cpu",
        num_rollouts=2,
    )

    # Model switched to eval during rollouts and restored to train afterward
    assert model.modes_seen == [False, False]
    assert model.training is True

    assert stats["rewards"] == [1.0, 0.0]
    assert [s["gen_len"] for s in stats["samples"]] == [2, 1]

    expected_adv = compute_advantages(torch.tensor([1.0, 0.0]))
    expected_logps = torch.tensor([-1.0, -2.0])
    expected_loss = -(expected_adv * expected_logps).mean().item()

    assert stats["loss"] == pytest.approx(expected_loss)
    assert stats["pg_loss"] == pytest.approx(expected_loss)
    assert stats["advantages"] == pytest.approx(expected_adv.tolist())

    # Loss tensor must backprop into model parameters
    stats["loss_tensor"].backward()
    assert model.weight.grad is not None
    assert model.weight.grad.item() == pytest.approx(expected_loss)


def test_compute_grpo_loss_keeps_eval_mode_if_started_in_eval(monkeypatch):
    model = DummyModel()
    model.eval()

    monkeypatch.setattr(
        grpo_mod,
        "sample_response",
        lambda **kwargs: (torch.tensor([0, 1, 2]), 2, r"\boxed{2}"),
    )
    monkeypatch.setattr(
        grpo_mod,
        "sequence_logprob",
        lambda m, token_ids, prompt_len: -1.0 * m.weight,
    )

    stats = compute_grpo_loss(
        model=model,
        tokenizer=None,
        example={"problem": "1+1", "answer": "2"},
        device="cpu",
        num_rollouts=2,
    )

    assert model.training is False
    # Identical rewards -> zero advantages -> zero loss
    assert stats["rewards"] == [1.0, 1.0]
    assert stats["loss"] == pytest.approx(0.0)


def test_compute_grpo_loss_gradient_step_reinforces_winning_rollout(monkeypatch):
    # Two independent scalar log-probs controlled by trainable parameters
    class TwoParamModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.good_logp = torch.nn.Parameter(torch.tensor(-2.0))
            self.bad_logp = torch.nn.Parameter(torch.tensor(-2.0))

    model = TwoParamModel()
    rollouts = [
        (torch.tensor([0, 1, 2]), 2, r"\boxed{4}"),  # correct -> positive advantage
        (torch.tensor([0, 1, 3]), 2, r"\boxed{9}"),  # wrong   -> negative advantage
    ]
    idx = {"i": 0}

    def fake_sample(**kwargs):
        out = rollouts[idx["i"]]
        idx["i"] += 1
        return out

    def fake_logprob(m, token_ids, prompt_len):
        return m.good_logp if token_ids[-1].item() == 2 else m.bad_logp

    monkeypatch.setattr(grpo_mod, "sample_response", fake_sample)
    monkeypatch.setattr(grpo_mod, "sequence_logprob", fake_logprob)

    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    opt.zero_grad()
    stats = compute_grpo_loss(
        model=model,
        tokenizer=None,
        example={"problem": "2+2", "answer": "4"},
        device="cpu",
        num_rollouts=2,
    )
    stats["loss_tensor"].backward()
    opt.step()

    # Gradient descent on GRPO loss must increase good_logp and decrease bad_logp
    assert model.good_logp.item() > -2.0
    assert model.bad_logp.item() < -2.0


def test_compute_grpo_loss_end_to_end_with_tiny_qwen3():
    torch.manual_seed(0)
    cfg = {
        "vocab_size": 32,
        "context_length": 64,
        "emb_dim": 16,
        "n_heads": 2,
        "n_layers": 2,
        "hidden_dim": 32,
        "head_dim": 8,
        "qk_norm": True,
        "n_kv_groups": 1,
        "rope_base": 10_000.0,
        "dtype": torch.float32,
    }
    model = Qwen3Model(cfg)

    class SimpleTokenizer:
        eos_token_id = None

        def encode(self, text: str) -> list[int]:
            return [1, 2, 3]

        def decode(self, ids: list[int]) -> str:
            # Make rollouts alternate between boxed correct and wrong answers based on first token
            return r"\boxed{4}" if ids and ids[0] % 2 == 0 else r"\boxed{0}"

    stats = compute_grpo_loss(
        model=model,
        tokenizer=SimpleTokenizer(),
        example={"problem": "2+2", "answer": "4"},
        device="cpu",
        num_rollouts=3,
        max_new_tokens=4,
    )

    assert len(stats["rewards"]) == 3
    assert len(stats["advantages"]) == 3
    assert len(stats["samples"]) == 3
    assert all(s["gen_len"] == 4 for s in stats["samples"])
    stats["loss_tensor"].backward()
    assert any(p.grad is not None for p in model.parameters())


# --- save_checkpoint ---


def test_save_checkpoint_creates_dir_and_roundtrips_state_dict(tmp_path):
    model = torch.nn.Linear(3, 2)
    ckpt_dir = tmp_path / "nested" / "ckpts"

    ckpt_path = save_checkpoint(model, ckpt_dir, step=50)

    assert ckpt_path == ckpt_dir / "qwen3-0.6B-rlvr-grpo-step00050.pth"
    assert ckpt_path.exists()

    loaded = torch.load(ckpt_path, weights_only=True)
    for k, v in model.state_dict().items():
        assert torch.equal(loaded[k], v)


def test_save_checkpoint_with_suffix_and_str_dir(tmp_path):
    model = torch.nn.Linear(2, 2)
    ckpt_path = save_checkpoint(model, str(tmp_path), step=7, suffix="interrupt")

    assert ckpt_path == tmp_path / "qwen3-0.6B-rlvr-grpo-step00007-interrupt.pth"
    assert ckpt_path.exists()


# --- append_csv_metrics ---


def test_append_csv_metrics_writes_header_once_and_appends_rows(tmp_path):
    csv_path = tmp_path / "logs" / "metrics.csv"

    append_csv_metrics(csv_path, 1, 10, -0.125, 0.5, 42.0)
    append_csv_metrics(str(csv_path), 2, 10, 0.25, 1.0, 30.5)

    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert lines == [
        "step,total_steps,loss,reward_avg,avg_response_len",
        "1,10,-0.125000,0.500000,42.000000",
        "2,10,0.250000,1.000000,30.500000",
    ]


# --- train_rlvr_grpo ---


def test_train_rlvr_grpo_updates_weights_logs_csv_and_saves_checkpoints(
    tmp_path, monkeypatch
):
    model = DummyModel()
    initial_weight = model.weight.item()
    seen_problems = []

    def fake_compute_grpo_loss(model, tokenizer, example, device, **kwargs):
        seen_problems.append(example["problem"])
        loss_tensor = -0.5 * model.weight
        return {
            "loss": loss_tensor.item(),
            "pg_loss": loss_tensor.item(),
            "rewards": [1.0, 0.0],
            "advantages": [0.7, -0.7],
            "samples": [
                {"text": r"\boxed{2}", "reward": 1.0, "gen_len": 10},
                {"text": r"\boxed{3}", "reward": 0.0, "gen_len": 20},
            ],
            "loss_tensor": loss_tensor,
        }

    monkeypatch.setattr(grpo_mod, "compute_grpo_loss", fake_compute_grpo_loss)

    math_data = [
        {"problem": "p1", "answer": "2"},
        {"problem": "p2", "answer": "4"},
    ]
    ckpt_dir = tmp_path / "ckpts"
    csv_path = tmp_path / "metrics.csv"

    returned = train_rlvr_grpo(
        model=model,
        tokenizer=None,
        math_data=math_data,
        device="cpu",
        steps=3,
        lr=0.1,
        checkpoint_every=2,
        checkpoint_dir=ckpt_dir,
        csv_log_path=csv_path,
    )

    assert returned is model
    assert model.weight.item() > initial_weight  # AdamW moved weight to decrease -0.5*w
    assert seen_problems == ["p1", "p2", "p1"]  # wraps around modulo len(math_data)

    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4  # header + 3 steps
    assert lines[0] == "step,total_steps,loss,reward_avg,avg_response_len"
    assert lines[1].startswith("1,3,") and lines[1].endswith(",0.500000,15.000000")
    assert lines[3].startswith("3,3,") and lines[3].endswith(",0.500000,15.000000")

    saved = sorted(p.name for p in ckpt_dir.glob("*.pth"))
    assert saved == ["qwen3-0.6B-rlvr-grpo-step00002.pth"]


def test_train_rlvr_grpo_defaults_steps_to_dataset_len(tmp_path, monkeypatch):
    model = DummyModel()
    calls = {"n": 0}

    def fake_compute_grpo_loss(model, tokenizer, example, device, **kwargs):
        calls["n"] += 1
        loss_tensor = 0.0 * model.weight
        return {
            "loss": 0.0,
            "pg_loss": 0.0,
            "rewards": [0.0, 0.0],
            "advantages": [0.0, 0.0],
            "samples": [{"text": "", "reward": 0.0, "gen_len": 1}],
            "loss_tensor": loss_tensor,
        }

    monkeypatch.setattr(grpo_mod, "compute_grpo_loss", fake_compute_grpo_loss)

    math_data = [
        {"problem": "p1", "answer": "1"},
        {"problem": "p2", "answer": "2"},
    ]
    train_rlvr_grpo(
        model=model,
        tokenizer=None,
        math_data=math_data,
        device="cpu",
        steps=None,
        checkpoint_every=0,
        checkpoint_dir=tmp_path / "ckpts",
        csv_log_path=tmp_path / "metrics.csv",
    )

    assert calls["n"] == 2


def test_train_rlvr_grpo_saves_interrupt_checkpoint_on_keyboard_interrupt(
    tmp_path, monkeypatch
):
    model = DummyModel()
    calls = {"n": 0}

    def fake_compute_grpo_loss(model, tokenizer, example, device, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        loss_tensor = -0.1 * model.weight
        return {
            "loss": loss_tensor.item(),
            "pg_loss": loss_tensor.item(),
            "rewards": [1.0, 0.0],
            "advantages": [0.7, -0.7],
            "samples": [{"text": r"\boxed{1}", "reward": 1.0, "gen_len": 4}],
            "loss_tensor": loss_tensor,
        }

    monkeypatch.setattr(grpo_mod, "compute_grpo_loss", fake_compute_grpo_loss)

    ckpt_dir = tmp_path / "ckpts"
    returned = train_rlvr_grpo(
        model=model,
        tokenizer=None,
        math_data=[{"problem": "p1", "answer": "1"}],
        device="cpu",
        steps=5,
        checkpoint_every=50,
        checkpoint_dir=ckpt_dir,
        csv_log_path=tmp_path / "metrics.csv",
    )

    assert returned is model
    interrupt_ckpts = list(ckpt_dir.glob("*-interrupt.pth"))
    assert len(interrupt_ckpts) == 1
