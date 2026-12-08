import time

import torch

from spark_reason.device import get_device
from spark_reason.evaluation import extract_final_answer, normalize_text
from spark_reason.generation import generate_stats, generate_text_stream_concat
from spark_reason.model import load_model_and_tokenizer

PROMPT = (
    r"If $a+b=3$ and $ab=\tfrac{13}{6}$, "
    r"what is the value of $a^2+b^2$?"
)

WHICH_MODEL = "base"
MAX_NEW_TOKENS = 2048  # listing 3.2; the reasoning model thinks for a while
# EXPECTED = r"\frac{14}{3}"  # (3)^2 - 2 * 13/6


def main():
    device = get_device()

    model, tokenizer = load_model_and_tokenizer(
        WHICH_MODEL, device=device, use_compile=False
    )
    start_time = time.time()

    model_answer = generate_text_stream_concat(
        model, tokenizer, PROMPT, device, MAX_NEW_TOKENS, verbose=False
    )

    end_time = time.time()

    # display(Latex(model_answer)) renders only in Jupyter, not in a terminal
    print("Model answer:", model_answer)
    extract_answer = extract_final_answer(model_answer)
    print("Extracted answer:", extract_answer)
    print("Normalized answer:", normalize_text(extract_answer))

    # Tensor must be on the model's device, else peak memory shows 0.00 GB.
    generate_stats(
        torch.tensor([tokenizer.encode(model_answer)], device=device),
        tokenizer,
        start_time,
        end_time,
    )


if __name__ == "__main__":
    main()
