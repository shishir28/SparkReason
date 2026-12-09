"""Evaluate Qwen3-0.6B on the first N MATH-500 problems (book section 3.9).

Needs network: load_model_and_tokenizer checks the weights each run, and the
dataset downloads into data/ on first use.
Usage: uv run python scripts/eval_math500.py [base|reasoning] [N]
Book reference (first 10): base 30%, reasoning 90%; reasoning on all 500: 50.8%.
"""

import sys

from spark_reason.data import load_math500_test
from spark_reason.device import get_device
from spark_reason.math500 import OUTPUTS_DIR, evaluate_math500_stream
from spark_reason.model import load_model_and_tokenizer

MAX_NEW_TOKENS = 2048  # book setting; the reasoning model needs room to think


def main():
    which_model = sys.argv[1] if len(sys.argv) > 1 else "base"
    num_examples = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    device = get_device()
    model, tokenizer = load_model_and_tokenizer(which_model, device)
    math_data = load_math500_test()[:num_examples]
    # Model name in the filename so base and reasoning logs don't overwrite.
    dev_name = str(device).replace(":", "-")
    out_path = OUTPUTS_DIR / f"math500_{which_model}-{dev_name}.jsonl"

    print(f"Model: {which_model} | Device: {device} | Problems: {len(math_data)}")
    evaluate_math500_stream(
        model,
        tokenizer,
        device,
        math_data,
        out_path=out_path,
        max_new_tokens=MAX_NEW_TOKENS,
    )


if __name__ == "__main__":
    main()
