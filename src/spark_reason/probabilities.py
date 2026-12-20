"""Probabilities the model gives to the tokens of a known text (book chapter 5)."""

import torch


@torch.inference_mode()
def calc_next_token_probas(
    model, tokenizer, prompt, device
) -> tuple[torch.Tensor, torch.Tensor]:
    """
        P(x₁ ∣ W) · P(x₂ ∣ x₁, W) · P(x₃ ∣ x_(1:2), W) · 
        … · P(x_T ∣ x_(1:T-1), W)                        
    """
    token_ids = torch.tensor(tokenizer.encode(prompt), device=device)
    logits = model(token_ids.unsqueeze(0)).squeeze(0)
    # all_probas is a 2D table:
    # rows = positions in the prompt,
    # columns = every word in the vocabulary.
    all_probas = torch.softmax(logits.float(), dim=-1)
    # If your prompt has 3 tokens ([2, 1, 3]), t_idx is tensor([0, 1]):
    t_idx = torch.arange(0, token_ids.shape[0] - 1, device=device)

    next_ids = token_ids[1:]
    # Get probabilities for each next token
    next_token_probabs = all_probas[t_idx, next_ids]

    prod_next_token_probas = torch.prod(next_token_probabs)

    return next_token_probabs, prod_next_token_probas


@torch.inference_mode()
def calc_next_token_logprobas(
    model, tokenizer, prompt, device
) -> tuple[torch.Tensor, torch.Tensor]:
    token_ids = torch.tensor(tokenizer.encode(prompt), device=device)
    logits = model(token_ids.unsqueeze(0)).squeeze(0)
    all_logprobas = torch.log_softmax(logits.float(), dim=-1)
    t_idx = torch.arange(0, token_ids.shape[0] - 1, device=device)
    next_ids = token_ids[1:]
    next_token_logprobabs = all_logprobas[t_idx, next_ids]

    sum_next_token_logprobas = torch.sum(next_token_logprobabs)

    return next_token_logprobabs, sum_next_token_logprobas
