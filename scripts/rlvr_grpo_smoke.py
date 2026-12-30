"""Smoke test for Chapter 6 RLVR / GRPO training on Qwen3-0.6B-base (book 6.4-6.11).

Downloads data/math_train.json on first run, runs a short GRPO training loop,
logs step metrics to outputs/, and saves a checkpoint at the end.

Usage: uv run python scripts/rlvr_grpo_smoke.py [steps] [num_rollouts]
"""

import random
import sys
import time
from pathlib import Path

import torch

from spark_reason.device import get_device
from spark_reason.grpo import train_rlvr_grpo
from spark_reason.grpo_monitoring import plot_grpo_metrics
from spark_reason.math_train import load_math_train
from spark_reason.model import load_model_and_tokenizer

OUTPUTS_DIR = Path(__file__).resolve().parents[1] / "outputs"
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.8
TOP_P = 0.9
LR = 1e-5
SEED = 42


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    num_rollouts = int(sys.argv[2]) if len(sys.argv) > 2 else 4

    device = get_device()
    print(f"Device: {device}")

    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)

    math_data = load_math_train()
    random.Random(SEED).shuffle(math_data)
    print(f"Loaded and shuffled {len(math_data)} MATH training problems")

    model, tokenizer = load_model_and_tokenizer(
        "base", device=device, use_compile=False
    )

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    checkpoint_dir = OUTPUTS_DIR / "checkpoints" / f"rlvr_grpo_{timestamp}"
    csv_log_path = OUTPUTS_DIR / f"rlvr_grpo_metrics_{timestamp}.csv"
    plot_path = OUTPUTS_DIR / f"rlvr_grpo_metrics_{timestamp}.png"

    print(
        f"Starting GRPO: steps={steps}, num_rollouts={num_rollouts}, "
        f"max_new_tokens={MAX_NEW_TOKENS}, temp={TEMPERATURE}, top_p={TOP_P}, lr={LR}"
    )
    print(f"Checkpoints: {checkpoint_dir}")
    print(f"CSV metrics: {csv_log_path}")
    print(f"Metrics plot: {plot_path}\n")

    start_time = time.perf_counter()
    train_rlvr_grpo(
        model=model,
        tokenizer=tokenizer,
        math_data=math_data,
        device=device,
        steps=steps,
        num_rollouts=num_rollouts,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        lr=LR,
        checkpoint_every=min(50, steps),
        checkpoint_dir=checkpoint_dir,
        csv_log_path=csv_log_path,
    )
    elapsed = time.perf_counter() - start_time
    mins, secs = divmod(elapsed, 60)
    print(
        f"\nTotal time: {int(mins)}m {secs:.1f}s "
        f"({elapsed:.1f}s total, {elapsed / steps:.2f}s/step)"
    )

    if csv_log_path.exists():
        plot_grpo_metrics(
            csv_path=csv_log_path,
            columns=["loss", "reward_avg", "avg_response_len", "eval_acc"],
            save_as=plot_path,
            show=False,
        )
        print(f"Saved metrics plot to {plot_path}")


if __name__ == "__main__":
    main()
