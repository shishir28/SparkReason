# 3. generate_text_basic_stream_cache (2.8): feeds only the newest token each step and reuses a KVCache.
# 4. A torch.compile(model) comparison (2.9), which belongs in scripts/generation_smoke.py.


import torch


@torch.inference_mode()
def generate_text_basic_stream(model, token_ids, max_new_tokens, eos_token_id=None):
    model.eval()

    for _ in range(max_new_tokens):
        out = model(token_ids)[:, -1]  # Get the score of the last token in the sequence
        next_token_id = torch.argmax(out, dim=-1, keepdim=True)  #
        if eos_token_id is not None and next_token_id.item() == eos_token_id:
            break
        yield next_token_id

        # Append the new token to the sequence
        token_ids = torch.cat([token_ids, next_token_id], dim=-1)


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
