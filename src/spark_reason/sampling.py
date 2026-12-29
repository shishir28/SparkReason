"""Temperature scaling and top-p (nucleus) sampling (book 4.4-4.5)."""

import torch
from reasoning_from_scratch.qwen3 import KVCache


def scale_logits_by_temperature(logits: torch.Tensor, temperature: float):
    if temperature <= 0:
        raise ValueError("Temperature must be positive")

    return logits / temperature


def top_p_filter(probas: torch.Tensor, top_p: float | None) -> torch.Tensor:
    # for example  probas = [0.10,0.40,0.05 0.30, 0.15]
    if top_p is None or top_p >= 1:
        return probas

    # sorted_probas = [0.40, 0.30, 0.15, 0.10, 0.05]
    # sorted_idx  [1,3, 4 ,0,2]
    sorted_probas, sorted_idx = torch.sort(probas, dim=1, descending=True)
    # cumprobas = [0.40, 0.70, 0.85, 0.95, 1.00]
    cumprobas = torch.cumsum(sorted_probas, dim=1)
    # prefix = [0.00, 0.40, 0.70, 0.85, 0.95]
    prefix = cumprobas - sorted_probas
    # Keep = [True, True, True, False, False]
    keep = prefix < top_p # top_p most likely 0.8.
    keep[:, 0] = True
    # keep_sorted  [0.40, 0.30, 0.15, 0.00, 0.00]
    # for true value  in keep , get value from sorted_probas else , 0
    keep_sorted = torch.where(keep, sorted_probas, torch.zeros_like(sorted_probas))

    # For each value in kept_sorted, put it at the position specified by sorted_idx
    # filtered = [0.00, 0.40, 0.00, 0.30, 0.15]
    # put surviving element at original index position
    filtered = torch.zeros_like(probas).scatter(1, sorted_idx, keep_sorted)
    # denom = [[0.85]]
    denom = torch.sum(filtered, dim=1, keepdim=True).clamp_min(1e-12)
    return filtered / denom


@torch.inference_mode()
def generate_text_top_p_stream_cache(
    model,
    token_ids,
    max_new_tokens,
    eos_token_id=None,
    temperature=0.0,
    top_p=None,
):
    model.eval()
    cache = KVCache(n_layers=model.cfg["n_layers"])
    model.reset_kv_cache()

    out = model(token_ids, cache=cache)[:, -1]
    for _ in range(max_new_tokens):
        if temperature is None or temperature == 0:
            next_token_id = torch.argmax(out, dim=-1, keepdim=True)
        else:
            logits = scale_logits_by_temperature(out, temperature=temperature)
            probas = torch.softmax(logits, dim=-1)
            probas = top_p_filter(probas, top_p)
            next_token_id = torch.multinomial(probas, num_samples=1)

        if eos_token_id is not None and next_token_id.item() == eos_token_id:
            break

        yield next_token_id

        # Get the score of the last token in the sequence
        out = model(next_token_id, cache=cache)[:, -1]
