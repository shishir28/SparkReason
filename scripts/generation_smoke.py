"""Run Qwen3-0.6B through both generators, eager and compiled; compare output and speed.

Needs the weights first: uv run python scripts/download_qwen3.py base
Usage: uv run python scripts/generation_smoke.py
"""

import time
from pathlib import Path

import torch
from reasoning_from_scratch.qwen3 import QWEN_CONFIG_06_B, Qwen3Model, Qwen3Tokenizer

from spark_reason.device import get_device
from spark_reason.generation import (
    generate_stats,
    generate_text_basic_stream,
    generate_text_basic_stream_cache,
)

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "qwen3"
PROMPT = "Explain large language models in a single sentence."
MAX_NEW_TOKENS = 50


def run(generate_fn, model, tokenizer, input_ids, label):
    print(f"--- {generate_fn.__name__} ({label}) ---")
    generated = []
    start = time.time()
    for token in generate_fn(
        model, input_ids, MAX_NEW_TOKENS, eos_token_id=tokenizer.eos_token_id
    ):
        generated.append(token)
        print(tokenizer.decode(token.squeeze(0).tolist()), end="", flush=True)
    torch.cuda.synchronize()  # wait for queued GPU work before stopping the clock
    end = time.time()
    print("\n")

    output_ids = torch.cat(generated, dim=1)
    generate_stats(output_ids, tokenizer, start, end)
    print()
    return output_ids


def main():
    device = get_device()

    tokenizer = Qwen3Tokenizer(tokenizer_file_path=MODEL_DIR / "tokenizer-base.json")
    model = Qwen3Model(QWEN_CONFIG_06_B)
    model.load_state_dict(torch.load(MODEL_DIR / "qwen3-0.6B-base.pth"))
    model.to(device)
    torch._dynamo.config.allow_unspec_int_on_nn_module = True
    model_compiled = torch.compile(model)

    input_ids = torch.tensor(tokenizer.encode(PROMPT), device=device).unsqueeze(0)
    print(f"Prompt: {PROMPT}\n")

    # Warm-up so the first timed run doesn't pay one-off CUDA initialisation costs.
    for _ in generate_text_basic_stream(model, input_ids, 5):
        pass

    uncached = run(generate_text_basic_stream, model, tokenizer, input_ids, "eager")
    cached = run(generate_text_basic_stream_cache, model, tokenizer, input_ids, "eager")

    assert torch.equal(uncached, cached), "cached and uncached outputs differ"
    print("Cached and uncached outputs are identical.")

    # Warm-up absorbs torch.compile tracing/codegen; each generator has its own graphs.
    for _ in generate_text_basic_stream(model_compiled, input_ids, 5):
        pass

    for _ in generate_text_basic_stream_cache(model_compiled, input_ids, 5):
        pass
    compiled_uncached = run(
        generate_text_basic_stream, model_compiled, tokenizer, input_ids, "compiled"
    )
    compiled_cached = run(
        generate_text_basic_stream_cache,
        model_compiled,
        tokenizer,
        input_ids,
        "compiled",
    )

    assert torch.equal(compiled_uncached, compiled_cached), (
        "compiled_cached and compiled_uncached outputs differ"
    )
    print("compiled_cached and compiled_uncached outputs are identical.")

    # Inductor's fused kernels can round differently: failure here is drift, not a bug.
    assert torch.equal(compiled_uncached, uncached), "compiled and eager outputs differ"
    print("Compiled and eager outputs are identical.")


if __name__ == "__main__":
    main()
