import time

import torch

from spark_reason.device import get_device
from spark_reason.generation import generate_stats, generate_text_basic_stream_cache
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

    input_token_ids_tensor = torch.tensor(
        tokenizer.encode(PROMPT), device=device
    ).unsqueeze(0)
    all_output_token_ids = []
    start_time = time.time()
    for token in generate_text_basic_stream_cache(
        model=model,
        token_ids=input_token_ids_tensor,
        max_new_tokens=MAX_NEW_TOKENS,
        eos_token_id=tokenizer.eos_token_id,
    ):
        token_id = token.squeeze(0)
        decoded_id = tokenizer.decode(token_id.tolist())
        all_output_token_ids.append(token_id)
        print(decoded_id, end="", flush=True)

    end_time = time.time()
    all_tokens = tokenizer.decode(all_output_token_ids)

    generate_stats(torch.cat(all_output_token_ids), tokenizer, start_time, end_time)

    # display(Latex(all_tokens))
    print(all_tokens)


if __name__ == "__main__":
    main()
