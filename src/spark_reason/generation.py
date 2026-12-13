import torch
from reasoning_from_scratch.qwen3 import KVCache


@torch.inference_mode()
def generate_text_basic_stream(model, token_ids, max_new_tokens, eos_token_id=None):
    model.eval()

    for _ in range(max_new_tokens):
        out = model(token_ids)[:, -1]  # Get the score of the last token in the sequence
        next_token_id = torch.argmax(out, dim=-1, keepdim=True)
        if eos_token_id is not None and next_token_id.item() == eos_token_id:
            break
        yield next_token_id

        # Append the new token to the sequence
        token_ids = torch.cat([token_ids, next_token_id], dim=-1)


@torch.inference_mode()
def generate_text_basic_stream_cache(
    model, token_ids, max_new_tokens, eos_token_id=None
):
    model.eval()

    cache = KVCache(n_layers=model.cfg["n_layers"])  # Initialize an empty KVCache
    model.reset_kv_cache()
    # Get the score of the last token in the sequence
    out = model(token_ids, cache=cache)[:, -1]

    for _ in range(max_new_tokens):
        next_token_id = torch.argmax(out, dim=-1, keepdim=True)
        if eos_token_id is not None and next_token_id.item() == eos_token_id:
            break
        yield next_token_id

        # Get the score of the last token in the sequence
        out = model(next_token_id, cache=cache)[:, -1]


def generate_text_stream_concat(
    model, tokenizer, prompt, device, max_new_tokens, verbose=False
):
    input_token_ids_tensor = torch.tensor(
        tokenizer.encode(prompt), device=device
    ).unsqueeze(0)

    all_output_token_ids = []
    for token in generate_text_basic_stream_cache(
        model=model,
        token_ids=input_token_ids_tensor,
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
    ):
        token_id = token.squeeze(0)
        all_output_token_ids.append(token_id.item())

        if verbose:
            decoded_id = tokenizer.decode(token_id.tolist())
            print(decoded_id, end="", flush=True)

    return tokenizer.decode(all_output_token_ids)


def generate_text_stream_concat_flex(
    model,
    tokenizer,
    prompt,
    device,
    max_new_tokens,
    verbose=False,
    generate_func=None,
    **generate_kwargs,
):
    if generate_func is None:
        generate_func = generate_text_basic_stream_cache

    input_token_ids_tensor = torch.tensor(
        tokenizer.encode(prompt), device=device
    ).unsqueeze(0)

    all_output_token_ids = []
    for token in generate_func(
        model=model,
        token_ids=input_token_ids_tensor,
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        **generate_kwargs,
    ):
        next_token_id = token.squeeze(0)
        all_output_token_ids.append(next_token_id.item())

        if verbose:
            decoded_id = tokenizer.decode(next_token_id.tolist())
            print(decoded_id, end="", flush=True)

    return tokenizer.decode(all_output_token_ids)


def generate_stats(output_token_ids, tokenizer, start_time, end_time):

    elapsed_time = end_time - start_time
    print(f"Elapsed time: {elapsed_time:.2f} seconds")
    token_generated = output_token_ids.numel()
    print(f"Tokens generated: {token_generated}")
    print(f"Tokens per second: {token_generated / elapsed_time:.2f}")

    for name, backend in (
        ("CUDA", getattr(torch, "cuda", None)),
        ("XPU", getattr(torch, "xpu", None)),
    ):
        if backend is not None and backend.is_available():
            device_type = output_token_ids.device.type

            max_mem_bytes = (
                torch.cuda.max_memory_allocated() if device_type == "cuda" else 0
            )
            max_mem_gb = max_mem_bytes / (1024**3)
            print(f"Peak memory allocated on {name}: {max_mem_gb:.2f} GB")

            backend.reset_peak_memory_stats()
