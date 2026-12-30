"""Smoke test for Chapter 7 GRPO improvements on Qwen3-0.6B-base (book 7.5-7.6).

Runs a short GRPO loop in either:
  - "kl"     : KL-regularized GRPO using make_ref_model + compute_grpo_loss_with_kl
  - "format" : <think>...</think> format-reward GRPO using compute_grpo_loss_plus_format_reward

Logs CSV metrics, saves a checkpoint and 2x2 metrics plot under outputs/, and reports runtime.

Usage: uv run python scripts/grpo_improved_smoke.py [kl|format] [steps] [num_rollouts]
"""

import random
import sys
import time
from pathlib import Path

import torch

from spark_reason.device import get_device
from spark_reason.format_reward import compute_grpo_loss_plus_format_reward
from spark_reason.grpo import append_csv_metrics, save_checkpoint
from spark_reason.grpo_improvements import compute_grpo_loss_with_kl, make_ref_model
from spark_reason.grpo_monitoring import plot_grpo_metrics
from spark_reason.math_train import load_math_train
from spark_reason.model import load_model_and_tokenizer

OUTPUTS_DIR = Path(__file__).resolve().parents[1] / "outputs"
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.8
TOP_P = 0.9
LR = 1e-5
KL_COEFF = 0.02
FORMAT_REWARD_WEIGHT = 0.5
SEED = 42


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "kl"
    if mode not in ("kl", "format"):
        raise ValueError(f"mode must be 'kl' or 'format', got {mode!r}")

    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    num_rollouts = int(sys.argv[3]) if len(sys.argv) > 3 else 4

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
    ref_model = make_ref_model(model, device=device) if mode == "kl" else None

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    checkpoint_dir = OUTPUTS_DIR / "checkpoints" / f"grpo_{mode}_{timestamp}"
    csv_log_path = OUTPUTS_DIR / f"grpo_{mode}_metrics_{timestamp}.csv"
    plot_path = OUTPUTS_DIR / f"grpo_{mode}_metrics_{timestamp}.png"

    print(
        f"Starting GRPO ({mode}): steps={steps}, num_rollouts={num_rollouts}, "
        f"max_new_tokens={MAX_NEW_TOKENS}, temp={TEMPERATURE}, top_p={TOP_P}, lr={LR}"
    )
    print(f"Checkpoints: {checkpoint_dir}")
    print(f"CSV metrics: {csv_log_path}")
    print(f"Metrics plot: {plot_path}\n")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    model.train()
    start_time = time.perf_counter()

    for step in range(steps):
        optimizer.zero_grad()
        current_step = step + 1
        example = math_data[step % len(math_data)]

        if mode == "kl":
            stats = compute_grpo_loss_with_kl(
                model=model,
                ref_model=ref_model,
                tokenizer=tokenizer,
                example=example,
                device=device,
                num_rollouts=num_rollouts,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                kl_coeff=KL_COEFF,
            )
            extra = f" kl_loss={stats['kl_loss']:.4f}"
        else:
            stats = compute_grpo_loss_plus_format_reward(
                model=model,
                tokenizer=tokenizer,
                example=example,
                device=device,
                num_rollouts=num_rollouts,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                format_reward_weight=FORMAT_REWARD_WEIGHT,
            )
            extra = ""

        stats["loss_tensor"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        reward_avg = sum(stats["rewards"]) / len(stats["rewards"])
        avg_resp_len = (
            sum(s["gen_len"] for s in stats["samples"]) / len(stats["samples"])
        )
        append_csv_metrics(
            csv_log_path,
            current_step,
            steps,
            stats["loss"],
            reward_avg,
            avg_resp_len,
        )
        print(
            f"[Step {current_step}/{steps}] "
            f"loss={stats['loss']:.4f}{extra} "
            f"reward_avg={reward_avg:.3f} "
            f"avg_resp_len={avg_resp_len:.1f}"
        )

    ckpt_path = save_checkpoint(model, checkpoint_dir, step=steps)
    print(f"\nSaved checkpoint to {ckpt_path}")

    elapsed = time.perf_counter() - start_time
    mins, secs = divmod(elapsed, 60)
    print(
        f"Total time: {int(mins)}m {secs:.1f}s "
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
