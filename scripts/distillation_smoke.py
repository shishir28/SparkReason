"""Smoke test for Chapter 8 reasoning distillation on Qwen3-0.6B-base (book 8.3-8.7).

Loads/caches deepseek-r1-math-train, tokenizes with the reasoning tokenizer,
filters by max_len, splits train/val, fine-tunes Qwen3-0.6B-base with
answer-only cross-entropy loss, and saves checkpoints + loss curve under outputs/.

Usage: uv run python scripts/distillation_smoke.py [num_train] [epochs] [max_len]
"""

import random
import sys
import time
from pathlib import Path

import torch

from spark_reason.device import get_device
from spark_reason.distill_data import (
    build_examples,
    filter_examples_by_max_len,
    load_distill_data,
)
from spark_reason.distillation import (
    evaluate_examples,
    plot_distill_metrics,
    train_distillation,
)
from spark_reason.model import load_model_and_tokenizer, load_reasoning_tokenizer

OUTPUTS_DIR = Path(__file__).resolve().parents[1] / "outputs"
PARTITION = "deepseek-r1-math-train"
VAL_SIZE = 20
LR = 5e-6
GRAD_CLIP_NORM = 1.0
SEED = 123


def main():
    num_train = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    max_len = int(sys.argv[3]) if len(sys.argv) > 3 else 2048

    device = get_device()
    print(f"Device: {device}")

    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)

    data = load_distill_data(partition=PARTITION)
    tokenizer = load_reasoning_tokenizer()
    examples, skipped = build_examples(data, tokenizer)
    filtered = filter_examples_by_max_len(examples, max_len=max_len)
    print(
        f"Prepared {len(filtered)} examples (<= {max_len} tokens, "
        f"from {len(examples)} tokenized, {skipped} skipped)"
    )

    random.Random(SEED).shuffle(filtered)
    val_examples = filtered[:VAL_SIZE]
    train_examples = filtered[VAL_SIZE : VAL_SIZE + num_train]
    print(
        f"Split: {len(train_examples)} train, {len(val_examples)} val "
        f"(seed={SEED})"
    )

    model, _ = load_model_and_tokenizer("base", device=device, use_compile=False)

    initial_val_loss = evaluate_examples(model, val_examples, device)
    print(f"Initial val_loss: {initial_val_loss:.4f}")

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    checkpoint_dir = OUTPUTS_DIR / "checkpoints" / f"distill_{timestamp}"
    csv_log_path = OUTPUTS_DIR / f"distill_metrics_{timestamp}.csv"
    plot_path = OUTPUTS_DIR / f"distill_metrics_{timestamp}.png"
    log_every = max(1, min(25, len(train_examples) // 4))

    print(
        f"\nStarting distillation: epochs={epochs}, steps={epochs * len(train_examples)}, "
        f"lr={LR}, grad_clip_norm={GRAD_CLIP_NORM}, log_every={log_every}"
    )
    print(f"Checkpoints:  {checkpoint_dir}")
    print(f"CSV metrics:  {csv_log_path}")
    print(f"Metrics plot: {plot_path}\n")

    start_time = time.perf_counter()
    train_distillation(
        model=model,
        train_examples=train_examples,
        val_examples=val_examples,
        device=device,
        epochs=epochs,
        lr=LR,
        grad_clip_norm=GRAD_CLIP_NORM,
        seed=SEED,
        log_every=log_every,
        checkpoint_dir=checkpoint_dir,
        csv_log_path=csv_log_path,
    )
    elapsed = time.perf_counter() - start_time
    total_steps = epochs * len(train_examples)
    mins, secs = divmod(elapsed, 60)
    print(
        f"\nTotal time: {int(mins)}m {secs:.1f}s "
        f"({elapsed:.1f}s total, {elapsed / total_steps:.2f}s/step)"
    )

    final_val_loss = evaluate_examples(model, val_examples, device)
    print(f"Final val_loss: {final_val_loss:.4f} (initial: {initial_val_loss:.4f})")

    if csv_log_path.exists():
        plot_distill_metrics(
            csv_path=csv_log_path,
            save_as=plot_path,
            show=False,
        )
        print(f"Saved metrics plot to {plot_path}")


if __name__ == "__main__":
    main()
