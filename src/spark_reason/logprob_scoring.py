"""Score an answer by the model's own confidence in it (book chapter 5)."""

import torch


@torch.inference_mode()
def avg_logprob_answer(model, tokenizer, prompt, answer, device="cpu") -> float:
    """Average log-probability of the answer tokens, given the prompt.

    Returns:
        A value <= 0; closer to 0 means more confident, not more correct.
    """
    # encode prompt and answer separately (you need the prompt length), then join
    prompt_ids = tokenizer.encode(prompt)
    answer_ids = tokenizer.encode(answer)
    full_ids = torch.tensor(prompt_ids + answer_ids, device=device)

    logits = model(full_ids.unsqueeze(0)).squeeze(0)
    logprobs = torch.log_softmax(logits.float(), dim=-1)

    start = len(prompt_ids) - 1
    end = full_ids.shape[0] - 1
    t_idx = torch.arange(start, end, device=device)
    next_tokens = full_ids[start + 1 : end + 1]
    next_tokens_logps = logprobs[t_idx, next_tokens]

    return torch.mean(next_tokens_logps)
