"""Compare self-consistency voting on a plain and a chain-of-thought prompt (book 4.6).

Usage: uv run python scripts/self_consistency_demo.py [num_samples]
"""

import sys

from spark_reason.device import get_device
from spark_reason.evaluation import render_prompt
from spark_reason.model import load_model_and_tokenizer
from spark_reason.self_consistency import self_consistency_vote

RAW_PROMPT = "Half the value of $3x-9$ is $x+37$. What is the value of $x$?"
PROMPT = render_prompt(RAW_PROMPT)  # expected answer: 83
PROMPT_COT = PROMPT + " \n\nExplain step by step."
MAX_NEW_TOKENS = 2048
SEED = 123


def main():
    num_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 3

    device = get_device()
    model, tokenizer = load_model_and_tokenizer(
        "base", device=device, use_compile=False
    )

    for name, prompt in [("plain", PROMPT), ("cot", PROMPT_COT)]:
        print(f"--- {name} ---")
        result = self_consistency_vote(
            model,
            tokenizer,
            prompt,
            device,
            num_samples=num_samples,
            max_new_tokens=MAX_NEW_TOKENS,
            seed=SEED,
        )
        print(f"{name}: {result['final_answer']!r} {result['counts']}")


if __name__ == "__main__":
    main()
