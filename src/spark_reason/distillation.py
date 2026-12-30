"""Reasoning distillation loss, evaluation, training loop, and plotting (book chapter 8.6-8.7)."""

import csv
import random
import time
from pathlib import Path

from matplotlib import pyplot as plt
import torch


def compute_example_loss(
    model, example: dict, device
) -> torch.Tensor:
    """Compute answer-only cross-entropy loss for one tokenized distillation example."""
    token_ids = example["token_ids"]
    prompt_len = example["prompt_len"]

    input_ids = torch.tensor(
        token_ids[:-1], dtype=torch.long, device=device
    ).unsqueeze(0)
    target_ids = torch.tensor(
        token_ids[1:], dtype=torch.long, device=device
    )

    logits = model(input_ids).squeeze(0)
    answer_start = max(prompt_len - 1, 0)

    loss = torch.nn.functional.cross_entropy(
        logits[answer_start:], target_ids[answer_start:]
    )
    return loss


@torch.no_grad()
def evaluate_examples(
    model, examples: list[dict], device
) -> float:
    """Return mean answer-only cross-entropy loss over `examples` in eval mode."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    num_examples = 0

    for example in examples:
        loss = compute_example_loss(model, example, device)
        total_loss += loss.item()
        num_examples += 1

    if was_training:
        model.train()

    return total_loss / num_examples


def save_distill_checkpoint(
    model, checkpoint_dir: str | Path, step: int, suffix: str = ""
) -> Path:
    """Save `model.state_dict()` to checkpoint_dir and return the saved Path."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"-{suffix}" if suffix else ""
    checkpoint_path = checkpoint_dir / f"qwen3-0.6B-distill-step{step:05d}{suffix}.pth"
    torch.save(model.state_dict(), checkpoint_path)
    return checkpoint_path


def append_distill_csv_metrics(
    csv_log_path: Path,
    epoch_idx: int,
    total_steps: int,
    train_loss: float,
    val_loss: float,
) -> None:
    """Append one distillation eval step to CSV (writing header if new)."""
    if not csv_log_path.exists():
        csv_log_path.write_text(
            "epoch,total_steps,train_loss,val_loss\n", encoding="utf-8"
        )

    with csv_log_path.open("a", encoding="utf-8") as f:
        f.write(
            f"{epoch_idx},{total_steps},{train_loss:.6f},"
            f"{val_loss:.6f}\n"
        )


def train_distillation(
    model,
    train_examples: list[dict],
    val_examples: list[dict],
    device,
    epochs: int = 2,
    lr: float = 5e-6,
    grad_clip_norm: float | None = None,
    seed: int = 123,
    log_every: int = 50,
    checkpoint_dir: str | Path = "outputs/checkpoints",
    csv_log_path: str | Path | None = None,
):
    """Run supervised distillation over `train_examples` with periodic validation and checkpointing."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    total_steps = epochs * len(train_examples)
    global_step = 0
    rng = random.Random(seed)

    if csv_log_path is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        csv_log_path = f"train_distillation_metrics_{timestamp}.csv"

    csv_log_path = Path(csv_log_path)

    for epoch in range(1, epochs + 1):
        epoch_examples = list(train_examples)
        rng.shuffle(epoch_examples)

        for example in epoch_examples:
            global_step += 1
            optimizer.zero_grad()
            loss = compute_example_loss(model, example, device)
            loss.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

            if log_every and global_step % log_every == 0:
                val_loss = evaluate_examples(model, val_examples, device)
                print(
                    f"[Epoch {epoch}/{epochs} "
                    f"Step {global_step}/{total_steps}] "
                    f"train_loss={loss.item():.4f} "
                    f"val_loss={val_loss:.4f}"
                )
                append_distill_csv_metrics(
                    csv_log_path=csv_log_path,
                    epoch_idx=epoch,
                    total_steps=global_step,
                    train_loss=loss.item(),
                    val_loss=val_loss,
                )

        checkpoint_path = save_distill_checkpoint(
            model,
            checkpoint_dir,
            step=global_step,
            suffix=f"epoch{epoch}",
        )
        print(f"Saved checkpoint to {checkpoint_path}")

    return model


def plot_distill_metrics(
    csv_path: str | Path,
    save_as: str | Path | None = None,
    show: bool = True,
) -> None:
    """Plot train_loss and val_loss against steps with a secondary Epoch x-axis."""
    total_steps, train_losses, val_losses, epoch_bounds = [], [], [], {}
    with Path(csv_path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row or not row.get("epoch"):
                continue
            epoch = int(row["epoch"])
            step = int(row["total_steps"])
            train_loss = float(row["train_loss"])
            val_loss = float(row["val_loss"])

            total_steps.append(step)
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            epoch_bounds.setdefault(epoch, [step, step])[1] = step

    fig, axes = plt.subplots(figsize=(7, 4))
    axes.plot(total_steps, train_losses, label="train_loss", alpha=0.3)
    axes.plot(total_steps, val_losses, label="val_loss")
    axes.set_xlabel("Total Steps")
    axes.set_ylabel("Loss")
    axes.legend()

    epoch_axis = axes.secondary_xaxis("bottom")
    epoch_axis.spines["bottom"].set_position(("outward", 45))
    epochs = sorted(epoch_bounds)
    epoch_axis.set_xticks(
        [(epoch_bounds[epoch][0] + epoch_bounds[epoch][1]) / 2 for epoch in epochs]
    )
    epoch_axis.set_xticklabels(epochs)
    epoch_axis.set_xlabel("Epoch")

    plt.tight_layout()
    if save_as is not None:
        plt.savefig(save_as)
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    
