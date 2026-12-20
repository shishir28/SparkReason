"""Compare self-refinement with heuristic_score and avg_logprob_answer (book 5.7-5.8).

Usage: uv run python scripts/self_refinement_demo.py [iterations]
"""

import sys

import torch

from spark_reason.device import get_device
from spark_reason.evaluation import grade_answer
from spark_reason.heuristic_scoring import heuristic_score
from spark_reason.logprob_scoring import avg_logprob_answer
from spark_reason.model import load_model_and_tokenizer
from spark_reason.refinement import self_refinement_loop

RAW_PROMPT = "Half the value of $3x-9$ is $x+37$. What is the value of $x$?"
EXPECTED = "83"
PROMPT_SUFFIX = " \n\nExplain step by step."
MAX_RESPONSE_TOKENS = 2048
MAX_CRITIQUE_TOKENS = 256
SEED = 123


def main():
    iterations = int(sys.argv[1]) if len(sys.argv) > 1 else 2

    device = get_device()
    print(f"Device: {device}")

    model, tokenizer = load_model_and_tokenizer(
        "base", device=device, use_compile=False
    )

    def logprob_score(answer: str, prompt: str) -> float:
        return float(
            avg_logprob_answer(
                model, tokenizer, prompt=prompt, answer=answer, device=device
            )
        )

    scorers = [
        ("heuristic_score", heuristic_score),
        ("avg_logprob_answer", logprob_score),
    ]

    for name, score_fn in scorers:
        print(f"\n--- {name} (iterations={iterations}, seed={SEED}) ---")
        torch.manual_seed(SEED)
        result = self_refinement_loop(
            model=model,
            tokenizer=tokenizer,
            raw_prompt=RAW_PROMPT,
            device=device,
            iterations=iterations,
            max_response_tokens=MAX_RESPONSE_TOKENS,
            max_critique_tokens=MAX_CRITIQUE_TOKENS,
            score_fn=score_fn,
            prompt_suffix=PROMPT_SUFFIX,
            verbose=True,
        )
        ok = grade_answer(result["final_extracted"], EXPECTED)
        print(
            f"{name}: final={result['final_extracted']!r} "
            f"(expected={EXPECTED!r}, correct={ok})"
        )


if __name__ == "__main__":
    main()
