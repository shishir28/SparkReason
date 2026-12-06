"""Run Qwen3-0.6B base through generate_text_basic_stream and print generate_stats.

Needs the weights first: uv run python scripts/download_qwen3.py base
Usage: uv run python scripts/generation_smoke.py
"""

import time
from pathlib import Path

import torch
from reasoning_from_scratch.qwen3 import QWEN_CONFIG_06_B, Qwen3Model, Qwen3Tokenizer

from spark_reason.device import get_device
from spark_reason.generation import generate_stats, generate_text_basic_stream

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "qwen3"
PROMPT = "Explain large language models in a single sentence."
MAX_NEW_TOKENS = 100


def main():
    device = get_device()

    tokenizer = Qwen3Tokenizer(tokenizer_file_path=MODEL_DIR / "tokenizer-base.json")
    model = Qwen3Model(QWEN_CONFIG_06_B)
    model.load_state_dict(torch.load(MODEL_DIR / "qwen3-0.6B-base.pth"))
    model.to(device)

    input_ids = torch.tensor(tokenizer.encode(PROMPT), device=device).unsqueeze(0)
    print(f"Prompt: {PROMPT}\n")

    generated = []
    start = time.time()
    for token in generate_text_basic_stream(
        model, input_ids, MAX_NEW_TOKENS, eos_token_id=tokenizer.eos_token_id
    ):
        generated.append(token)
        print(tokenizer.decode(token.squeeze(0).tolist()), end="", flush=True)
    torch.cuda.synchronize()  # wait for queued GPU work before stopping the clock
    end = time.time()
    print("\n")

    generate_stats(torch.cat(generated, dim=1), tokenizer, start, end)


if __name__ == "__main__":
    main()
