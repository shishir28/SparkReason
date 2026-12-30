"""GRPO training metrics, smoothing, plotting, and policy entropy diagnostics (book chapter 7.2-7.3)."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from spark_reason.grpo import compute_advantages


def moving_average(
    values: list[float], window_fraction: float = 0.25
) -> list[float]:
    # Smooths out noisy step-by-step spikes by averaging each point with recent
    # history (like a rolling average of daily sales) so the real trend is clear.
    sequence_length = len(values)

    window_size = max(1, int(window_fraction * sequence_length))
    smoothed = []

    for i in range(sequence_length):
        start_idx = max(0, i - window_size + 1)
        window_mean = sum(values[start_idx : i + 1]) / (i - start_idx + 1)
        smoothed.append(window_mean)
    return smoothed


def plot_grpo_metrics(
    csv_path: str | Path,
    columns: list[str],
    save_as: str | Path | None = None,
    show: bool = True,
) -> None:
    # Turns the training log CSV into a 2x2 KPI dashboard: raw + smoothed trend
    # lines for continuous metrics, bar plots for periodic eval_acc, hiding empty panels.
    data = {name: {"steps": [], "values": []} for name in columns}

    with Path(csv_path).open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row or not row.get("step"):
                continue
            step = int(row["step"])

            for name in columns:
                value_str = row.get(name)
                if value_str:
                    data[name]["steps"].append(step)
                    data[name]["values"].append(float(value_str))

    # Creates a 6×4 inch figure (fig) containing a 2×2 grid of 4 subplots (axes) that share
    # the same x-axis scale.
    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(6, 4))
    axes = axes.ravel()

    for i, name in enumerate(columns):
        steps = data[name]["steps"]
        values = data[name]["values"]
        if not values:
            fig.delaxes(axes[i])
            continue

        if name == "eval_acc":
            axes[i].bar(steps, values, width=20)
        else:
            axes[i].plot(steps, values, alpha=0.4)
            axes[i].plot(steps, moving_average(values))

        axes[i].set_ylabel(name)

    for j in (2, 3):
        if axes[j] in fig.axes:
            axes[j].set_xlabel("Step")

    plt.tight_layout()
    if save_as is not None:
        plt.savefig(save_as)
    if show:
        plt.show()
    else:
        plt.close(fig)


def compute_advantage_stats(
    rewards_list: list[float],
) -> tuple[torch.Tensor, float, float]:
    """Compute group-normalized GRPO advantages along with their mean and std.

    Returns:
        (advantages, adv_avg, adv_std)
    """
    rewards = torch.tensor(rewards_list, dtype=torch.float32)
    advantages = compute_advantages(rewards)
    advantage_avg = advantages.mean().item()
    advantage_std = advantages.std().item()

    return advantages, advantage_avg, advantage_std


def sequence_logprob_and_entropy(
    model, token_ids: torch.Tensor, prompt_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = model(token_ids.unsqueeze(0)).squeeze(0).float()
    logprobs = torch.log_softmax(logits, dim=-1)

    targets = token_ids[1:]
    selected = logprobs[:-1].gather(1, targets.unsqueeze(-1)).squeeze(-1)
    
    logp_all_steps = torch.sum(selected[prompt_len - 1 :])
    
    # keeps only the model's full vocabulary 
    # distributions for the answer steps (ignoring the prompt).
    
    all_answer_logprobs = logprobs[:-1][prompt_len - 1 :]
    if all_answer_logprobs.numel() == 0:
        entropy_all_steps = logp_all_steps.new_tensor(0.0)
    else:
        all_answer_probs = torch.exp(all_answer_logprobs)
        plogp = all_answer_probs * all_answer_logprobs
        step_entropy = -torch.sum(plogp, dim=-1)
        entropy_all_steps = torch.mean(step_entropy)

    return logp_all_steps, entropy_all_steps
