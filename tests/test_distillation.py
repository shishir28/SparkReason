import csv

import torch
import torch.nn.functional as F

from spark_reason.distillation import (
    append_distill_csv_metrics,
    compute_example_loss,
    evaluate_examples,
    plot_distill_metrics,
    save_distill_checkpoint,
    train_distillation,
)

CPU = torch.device("cpu")


class TinyLM(torch.nn.Module):
    """Minimal causal LM returning (B, T, vocab_size) logits."""

    def __init__(self, vocab_size: int = 16, emb_dim: int = 8):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab_size, emb_dim)
        self.head = torch.nn.Linear(emb_dim, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.emb(input_ids))


# --- compute_example_loss ---


def test_compute_example_loss_masks_prompt_tokens():
    # Fixed logits per position so we can verify exact answer-only cross-entropy
    # and confirm prompt positions do not affect the loss.
    vocab = 5
    base_logits = torch.tensor(
        [
            [0.1, 0.2, 0.3, 0.4, 0.5],  # predicts token 1 (prompt)
            [0.5, 0.4, 0.3, 0.2, 0.1],  # predicts token 2 (prompt)
            [1.0, 0.0, 0.0, 2.0, 0.0],  # predicts token 3 (first answer token)
            [0.0, 0.0, 0.0, 0.0, 3.0],  # predicts token 4 (EOS)
        ],
        dtype=torch.float32,
    )

    class FixedLogitsModel(torch.nn.Module):
        def __init__(self, logits: torch.Tensor):
            super().__init__()
            self.logits = logits

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.logits.unsqueeze(0)

    example = {"token_ids": [0, 1, 2, 3, 4], "prompt_len": 3}

    loss1 = compute_example_loss(FixedLogitsModel(base_logits), example, CPU)

    # Perturb prompt prediction positions (indices 0 and 1); answer_start = 3 - 1 = 2
    perturbed = base_logits.clone()
    perturbed[:2] = 99.0
    loss2 = compute_example_loss(FixedLogitsModel(perturbed), example, CPU)

    expected = F.cross_entropy(base_logits[2:], torch.tensor([3, 4], dtype=torch.long))
    assert torch.allclose(loss1, expected)
    assert torch.allclose(loss1, loss2)


def test_compute_example_loss_clamps_zero_prompt_len():
    torch.manual_seed(0)
    model = TinyLM(vocab_size=10)
    example = {"token_ids": [1, 2, 3, 4], "prompt_len": 0}

    loss = compute_example_loss(model, example, CPU)

    logits = model(torch.tensor([[1, 2, 3]], dtype=torch.long)).squeeze(0)
    expected = F.cross_entropy(logits, torch.tensor([2, 3, 4], dtype=torch.long))
    assert torch.allclose(loss, expected)


def test_compute_example_loss_flows_gradients():
    torch.manual_seed(0)
    model = TinyLM(vocab_size=12)
    example = {"token_ids": [1, 2, 3, 4, 5], "prompt_len": 2}

    loss = compute_example_loss(model, example, CPU)
    assert loss.requires_grad
    loss.backward()

    assert model.head.weight.grad is not None
    assert model.head.weight.grad.abs().sum().item() > 0


# --- evaluate_examples ---


def test_evaluate_examples_returns_mean_float_and_restores_mode():
    torch.manual_seed(0)
    seen_training_flags = []

    class ModeTrackingLM(TinyLM):
        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            seen_training_flags.append(self.training)
            return super().forward(input_ids)

    model = ModeTrackingLM(vocab_size=12)
    examples = [
        {"token_ids": [1, 2, 3, 4], "prompt_len": 2},
        {"token_ids": [2, 3, 4, 5, 6], "prompt_len": 3},
    ]

    model.train()
    mean_loss = evaluate_examples(model, examples, CPU)

    assert isinstance(mean_loss, float)
    assert seen_training_flags == [False, False]  # ran in eval mode
    assert model.training is True  # restored train mode

    with torch.no_grad():
        expected = sum(
            compute_example_loss(model, ex, CPU).item() for ex in examples
        ) / len(examples)
    assert abs(mean_loss - expected) < 1e-6


def test_evaluate_examples_keeps_eval_mode_when_already_eval():
    torch.manual_seed(0)
    model = TinyLM(vocab_size=12)
    model.eval()
    examples = [{"token_ids": [1, 2, 3, 4], "prompt_len": 2}]

    evaluate_examples(model, examples, CPU)
    assert model.training is False


# --- save_distill_checkpoint ---


def test_save_distill_checkpoint_writes_loadable_weights(tmp_path):
    torch.manual_seed(0)
    model = TinyLM(vocab_size=8)
    ckpt_dir = tmp_path / "nested" / "ckpts"

    path = save_distill_checkpoint(model, ckpt_dir, step=42)
    assert path == ckpt_dir / "qwen3-0.6B-distill-step00042.pth"
    assert path.exists()

    loaded = torch.load(path, weights_only=True)
    for k, v in model.state_dict().items():
        assert torch.equal(loaded[k], v)


def test_save_distill_checkpoint_with_suffix(tmp_path):
    model = TinyLM(vocab_size=8)
    path = save_distill_checkpoint(model, tmp_path, step=100, suffix="epoch1")
    assert path == tmp_path / "qwen3-0.6B-distill-step00100-epoch1.pth"
    assert path.exists()


# --- append_distill_csv_metrics ---


def test_append_distill_csv_metrics_writes_header_once_and_appends_rows(tmp_path):
    csv_path = tmp_path / "metrics.csv"

    append_distill_csv_metrics(csv_path, epoch_idx=1, total_steps=50, train_loss=1.5, val_loss=1.25)
    append_distill_csv_metrics(csv_path, epoch_idx=2, total_steps=100, train_loss=0.75, val_loss=0.8)

    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert lines == [
        "epoch,total_steps,train_loss,val_loss",
        "1,50,1.500000,1.250000",
        "2,100,0.750000,0.800000",
    ]

    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[1]["epoch"] == "2"
    assert rows[1]["total_steps"] == "100"


# --- train_distillation ---


def test_train_distillation_updates_weights_logs_csv_and_saves_checkpoints(tmp_path):
    torch.manual_seed(0)
    model = TinyLM(vocab_size=12)
    initial_weight = model.head.weight.detach().clone()

    train_examples = [
        {"token_ids": [1, 2, 3, 4, 5], "prompt_len": 2},
        {"token_ids": [2, 3, 4, 5, 6], "prompt_len": 2},
        {"token_ids": [3, 4, 5, 6, 7], "prompt_len": 2},
    ]
    val_examples = [{"token_ids": [1, 2, 3, 4, 5], "prompt_len": 2}]

    ckpt_dir = tmp_path / "ckpts"
    csv_path = tmp_path / "metrics.csv"

    returned = train_distillation(
        model=model,
        train_examples=train_examples,
        val_examples=val_examples,
        device=CPU,
        epochs=2,
        lr=1e-2,
        grad_clip_norm=1.0,
        seed=42,
        log_every=2,
        checkpoint_dir=ckpt_dir,
        csv_log_path=csv_path,
    )

    assert returned is model
    assert not torch.equal(model.head.weight, initial_weight)

    # 2 epochs * 3 examples = 6 steps; log_every=2 -> steps 2, 4, 6
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["total_steps"]) for r in rows] == [2, 4, 6]
    assert [int(r["epoch"]) for r in rows] == [1, 2, 2]

    # One checkpoint per epoch
    assert (ckpt_dir / "qwen3-0.6B-distill-step00003-epoch1.pth").exists()
    assert (ckpt_dir / "qwen3-0.6B-distill-step00006-epoch2.pth").exists()


def test_train_distillation_is_reproducible_with_same_seed(tmp_path):
    train_examples = [
        {"token_ids": [1, 2, 3, 4], "prompt_len": 2},
        {"token_ids": [2, 3, 4, 5], "prompt_len": 2},
        {"token_ids": [3, 4, 5, 6], "prompt_len": 2},
    ]
    val_examples = [{"token_ids": [1, 2, 3, 4], "prompt_len": 2}]

    torch.manual_seed(7)
    m1 = TinyLM(vocab_size=10)
    torch.manual_seed(7)
    m2 = TinyLM(vocab_size=10)

    train_distillation(
        m1, train_examples, val_examples, CPU, epochs=2, lr=1e-2, seed=99,
        log_every=0, checkpoint_dir=tmp_path / "c1", csv_log_path=tmp_path / "m1.csv",
    )
    train_distillation(
        m2, train_examples, val_examples, CPU, epochs=2, lr=1e-2, seed=99,
        log_every=0, checkpoint_dir=tmp_path / "c2", csv_log_path=tmp_path / "m2.csv",
    )

    for k in m1.state_dict():
        assert torch.allclose(m1.state_dict()[k], m2.state_dict()[k])


# --- plot_distill_metrics ---


def test_plot_distill_metrics_saves_png(tmp_path):
    csv_path = tmp_path / "metrics.csv"
    append_distill_csv_metrics(csv_path, epoch_idx=1, total_steps=50, train_loss=2.0, val_loss=1.8)
    append_distill_csv_metrics(csv_path, epoch_idx=1, total_steps=100, train_loss=1.5, val_loss=1.4)
    append_distill_csv_metrics(csv_path, epoch_idx=2, total_steps=150, train_loss=1.1, val_loss=1.2)
    append_distill_csv_metrics(csv_path, epoch_idx=2, total_steps=200, train_loss=0.9, val_loss=1.0)

    out_png = tmp_path / "distill_curve.png"
    plot_distill_metrics(csv_path, save_as=out_png, show=False)

    assert out_png.exists()
    assert out_png.stat().st_size > 0
