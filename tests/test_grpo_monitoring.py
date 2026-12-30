import math

import matplotlib
import matplotlib.pyplot as plt
import pytest
import torch

matplotlib.use("Agg")

from spark_reason.grpo_monitoring import (
    compute_advantage_stats,
    moving_average,
    plot_grpo_metrics,
    sequence_logprob_and_entropy,
)
from spark_reason.rollouts import sequence_logprob

# --- moving_average ---


def test_moving_average_matches_trailing_window():
    # len=8, window_fraction=0.25 -> window_size=2
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    expected = [1.0, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]
    assert moving_average(values, window_fraction=0.25) == pytest.approx(expected)


def test_moving_average_empty_and_single():
    assert moving_average([]) == []
    assert moving_average([5.0]) == pytest.approx([5.0])


def test_moving_average_zero_fraction_uses_window_size_one():
    values = [2.0, 7.0, 4.0, 9.0]
    assert moving_average(values, window_fraction=0.0) == pytest.approx(values)


def test_moving_average_full_fraction_is_cumulative_mean():
    values = [2.0, 4.0, 6.0, 8.0]
    assert moving_average(values, window_fraction=1.0) == pytest.approx(
        [2.0, 3.0, 4.0, 5.0]
    )


# --- plot_grpo_metrics ---


def test_plot_grpo_metrics_saves_png_and_closes_figure(tmp_path):
    csv_path = tmp_path / "metrics.csv"
    csv_path.write_text(
        "step,loss,reward_avg,avg_response_len,eval_acc\n"
        "1,0.5,0.2,100,\n"
        "2,0.4,0.5,115,0.25\n"
        "3,0.3,0.7,130,\n"
        "4,0.2,0.8,140,0.50\n",
        encoding="utf-8",
    )
    out_png = tmp_path / "grpo.png"

    plot_grpo_metrics(
        csv_path,
        columns=["loss", "reward_avg", "avg_response_len", "eval_acc"],
        save_as=out_png,
        show=False,
    )

    assert out_png.exists()
    assert out_png.stat().st_size > 0
    assert plt.get_fignums() == []


def test_plot_grpo_metrics_skips_missing_columns_and_blank_rows(tmp_path):
    csv_path = tmp_path / "partial.csv"
    csv_path.write_text(
        "step,loss,reward_avg\n"
        "\n"
        ",9.9,9.9\n"
        "1,0.8,0.0\n"
        "2,0.6,0.5\n",
        encoding="utf-8",
    )
    out_png = tmp_path / "partial.png"

    plot_grpo_metrics(
        csv_path,
        columns=["loss", "reward_avg", "avg_response_len", "eval_acc"],
        save_as=out_png,
        show=False,
    )

    assert out_png.exists()
    assert out_png.stat().st_size > 0
    assert plt.get_fignums() == []


# --- compute_advantage_stats ---


def test_compute_advantage_stats_mixed_rewards():
    adv, adv_avg, adv_std = compute_advantage_stats([0.0, 1.0, 0.0, 1.0])

    assert adv.shape == (4,)
    assert adv_avg == pytest.approx(0.0, abs=1e-6)
    assert adv_std == pytest.approx(1.0, abs=1e-3)
    assert adv[1] > 0 and adv[0] < 0


def test_compute_advantage_stats_all_equal_rewards_gives_zero():
    adv, adv_avg, adv_std = compute_advantage_stats([1.0, 1.0, 1.0, 1.0])

    assert torch.allclose(adv, torch.zeros(4))
    assert adv_avg == pytest.approx(0.0)
    assert adv_std == pytest.approx(0.0)


def test_compute_advantage_stats_accepts_int_rewards():
    adv, adv_avg, adv_std = compute_advantage_stats([0, 1, 0, 1])

    assert adv.dtype == torch.float32
    assert adv_avg == pytest.approx(0.0, abs=1e-6)
    assert adv_std == pytest.approx(1.0, abs=1e-3)


# --- sequence_logprob_and_entropy ---


class TinyLogitsModel(torch.nn.Module):
    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self.logits = torch.nn.Parameter(logits.clone())

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.logits[: token_ids.shape[1]].unsqueeze(0)


def test_sequence_logprob_and_entropy_matches_sequence_logprob_and_has_grad():
    logits = torch.tensor(
        [
            [2.0, 1.0, 0.0, 3.0],
            [-1.0, 0.5, 1.0, 0.0],
            [0.3, -0.2, 2.0, 1.0],
            [0.1, 0.2, 0.3, 0.4],
        ],
        dtype=torch.float32,
    )
    model = TinyLogitsModel(logits)
    token_ids = torch.tensor([0, 1, 2, 3])

    logp, entropy = sequence_logprob_and_entropy(model, token_ids, prompt_len=2)
    ref_logp = sequence_logprob(model, token_ids, prompt_len=2)

    assert torch.allclose(logp, ref_logp)
    assert entropy.item() > 0.0

    logp.backward()
    assert model.logits.grad is not None
    assert model.logits.grad.abs().sum().item() > 0.0


def test_sequence_logprob_and_entropy_uniform_vs_peaked():
    token_ids = torch.tensor([0, 1, 2, 3])
    uniform_model = TinyLogitsModel(torch.zeros(4, 4, dtype=torch.float32))
    peaked_logits = torch.tensor(
        [[10.0, 0.0, 0.0, 0.0]] * 4, dtype=torch.float32
    )
    peaked_model = TinyLogitsModel(peaked_logits)

    _, ent_uniform = sequence_logprob_and_entropy(
        uniform_model, token_ids, prompt_len=2
    )
    _, ent_peaked = sequence_logprob_and_entropy(
        peaked_model, token_ids, prompt_len=2
    )

    assert ent_uniform.item() == pytest.approx(math.log(4))
    assert ent_peaked.item() < ent_uniform.item()


def test_sequence_logprob_and_entropy_empty_generation():
    model = TinyLogitsModel(torch.zeros(2, 4, dtype=torch.float32))
    logp, entropy = sequence_logprob_and_entropy(
        model, torch.tensor([0, 1]), prompt_len=2
    )

    assert logp.item() == pytest.approx(0.0)
    assert entropy.item() == pytest.approx(0.0)


def test_sequence_logprob_and_entropy_bfloat16_outputs_float32():
    logits = torch.randn(4, 5, generator=torch.Generator().manual_seed(0)).to(
        torch.bfloat16
    )
    model = TinyLogitsModel(logits)
    logp, entropy = sequence_logprob_and_entropy(
        model, torch.tensor([0, 1, 2, 3]), prompt_len=2
    )

    assert logp.dtype == torch.float32
    assert entropy.dtype == torch.float32
