"""Rollout sampling, verifiable rewards, and differentiable sequence logprobs (book chapter 6.5-6.8)."""

import torch
from reasoning_from_scratch.qwen3 import KVCache

from spark_reason.evaluation import extract_final_answer, grade_answer
from spark_reason.sampling import top_p_filter


@torch.no_grad()
def sample_response(
    model,
    tokenizer,
    prompt: str,
    device,
    max_new_tokens: int = 512,
    temperature: float = 0.8,
    top_p: float = 0.9,
) -> tuple[torch.Tensor, int, str]:
    """Sample one rollout from `model` using KV cache, temperature, and top-p."""
    input_ids = torch.tensor(tokenizer.encode(prompt), device=device)

    cache = KVCache(n_layers=model.cfg["n_layers"])
    model.reset_kv_cache()
    logits = model(input_ids.unsqueeze(0), cache=cache)[:, -1]

    generated = []
    for step in range(max_new_tokens):
        if temperature and temperature != 1.0:
            logits = logits / temperature

        probas = torch.softmax(logits.float(), dim=-1)
        probas = top_p_filter(probas, top_p)
        next_token = torch.multinomial(probas, num_samples=1)

        token_id = next_token.item()
        generated.append(token_id)

        if (
            tokenizer.eos_token_id is not None
            and token_id == tokenizer.eos_token_id
        ):
            break
        if step + 1 < max_new_tokens:
            logits = model(next_token, cache=cache)[:, -1]

    full_token_ids = torch.cat(
        [
            input_ids,
            torch.tensor(generated, device=device, dtype=input_ids.dtype),
        ]
    )

    return full_token_ids, input_ids.numel(), tokenizer.decode(generated)


def reward_rlvr(answer_text: str, ground_truth: str) -> float:
    """Verifiable binary reward: 1.0 if a boxed final answer grades correct, else 0.0."""
    extracted = extract_final_answer(answer_text, fallback=None)
    if not extracted:
        return 0.0

    correct = grade_answer(extracted, ground_truth)
    return float(correct)


def sequence_logprob(
    model, token_ids: torch.Tensor, prompt_len: int
) -> torch.Tensor:
    """Differentiable sum of log-probabilities over the generated (non-prompt) tokens."""
    logits = model(token_ids.unsqueeze(0)).squeeze(0).float()
    logprobs = torch.log_softmax(logits, dim=-1)
    selected = logprobs[:-1].gather(1, token_ids[1:].unsqueeze(-1)).squeeze(-1)

    return torch.sum(selected[prompt_len - 1 :])
