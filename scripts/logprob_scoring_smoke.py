"""Score candidate answers with avg_logprob_answer on Qwen3-0.6B (book 5.6).

Usage: uv run python scripts/logprob_scoring_smoke.py
"""

from spark_reason.device import get_device
from spark_reason.logprob_scoring import avg_logprob_answer
from spark_reason.model import load_model_and_tokenizer


def main():
    device = get_device()
    print(f"Device: {device}")

    model, tokenizer = load_model_and_tokenizer(
        "base", device=device, use_compile=False
    )

    cases = [
        (
            "What is the capital of Germany?",
            [
                " The capital of Germany is Berlin.",
                " The capital of Germany is Bridge.",
            ],
        ),
        (
            "Half the value of $3x-9$ is $x+37$. What is the value of $x$?",
            [
                r" \boxed{83}",
                r" \boxed{10}",
            ],
        ),
    ]

    for prompt, answers in cases:
        print(f"\nPrompt: {prompt}")
        for answer in answers:
            score = avg_logprob_answer(
                model, tokenizer, prompt=prompt, answer=answer, device=device
            )
            print(f"  {answer!r} -> {float(score):.4f}")


if __name__ == "__main__":
    main()
