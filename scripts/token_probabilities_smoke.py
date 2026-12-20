import torch

from spark_reason.device import get_device
from spark_reason.model import load_model_and_tokenizer
from spark_reason.probabilities import (
    calc_next_token_logprobas,
    calc_next_token_probas,
)


def main():
    device = get_device()
    print(f"Device: {device}")

    model, tokenizer = load_model_and_tokenizer(which_model="base", device=device)

    prompts = [
        "The capital of Germany is Berlin",
        "The capital of Germany is Bridge",
        (
            "The capital of Germany is Berlin, and it is well known for its "
            "history, culture, museums, parks, public transit, and universities "
            "across many neighborhoods."
        ),
    ]

    for prompt in prompts:
        probas, joint_proba = calc_next_token_probas(model, tokenizer, prompt, device)
        logprobas, joint_log = calc_next_token_logprobas(
            model, tokenizer, prompt, device
        )

        print(f"\nPrompt ({probas.numel() + 1} tokens): {prompt}")
        print(f"  probas shape: {tuple(probas.shape)}, joint proba: {joint_proba.item():.4e}")
        print(
            f"  logprobas shape: {tuple(logprobas.shape)}, "
            f"joint logproba: {joint_log.item():.4f}, "
            f"exp(joint_log): {torch.exp(joint_log).item():.4e}"
        )


if __name__ == "__main__":
    main()
