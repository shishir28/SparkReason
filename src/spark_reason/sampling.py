"""Temperature scaling and top-p (nucleus) sampling (book 4.4-4.5)."""

import torch


def scale_logits_by_temperature(logits: torch.Tensor, temperature: float):
    """Divide logits by temperature (book 4.4.2).

    temperature < 1 sharpens the distribution, > 1 flattens it.

    Raises:
        ValueError: if temperature <= 0 (0 means greedy; handle it in the caller).
    """
    # TODO: validate temperature > 0
    # TODO: return logits / temperature
    raise NotImplementedError


def top_p_filter(probas: torch.Tensor, top_p: float | None) -> torch.Tensor:
    """Keep the smallest set of top tokens whose mass reaches top_p (book 4.5.1).

    Args:
        probas: (batch, vocab) probabilities, rows summing to 1.
        top_p: cumulative-probability cutoff; None or >= 1.0 disables the filter.

    Returns:
        Same shape as probas, tokens outside the nucleus zeroed, rows renormalised.
    """
    # TODO: return probas unchanged if top_p is None or >= 1.0
    # TODO: sort descending (torch.sort, dim=1) and take cumsum
    # TODO: keep a token if the mass *before* it (cumsum - p) < top_p;
    #       always keep the top token (keep[:, 0] = True)
    # TODO: zero the rest, scatter back to original order, renormalise
    #       (clamp_min the denominator to avoid divide-by-zero)
    raise NotImplementedError


@torch.inference_mode()
def generate_text_top_p_stream_cache(
    model,
    token_ids,
    max_new_tokens,
    eos_token_id=None,
    temperature=0.0,
    top_p=None,
):
    """KV-cached streaming generation with temperature + top-p (book 4.4.4, 4.5.2).

    temperature None/0 -> greedy argmax (matches generate_text_basic_stream_cache).
    top_p=None -> plain temperature sampling, so this also covers the book's
    generate_text_temp_stream_cache.

    Yields:
        (1, 1) tensor with the next token id, on token_ids.device.
    """
    # TODO: same KVCache setup / prefill as generate_text_basic_stream_cache
    # TODO: per step: greedy if temperature is None or 0, else
    #       scale_logits_by_temperature -> softmax -> top_p_filter -> multinomial
    # TODO: decide where to sample: book does multinomial on .cpu() for
    #       reproducible seeds; on-GPU is faster but seeded outputs differ
    # TODO: stop on eos_token_id, yield token, feed it back with cache
    raise NotImplementedError
