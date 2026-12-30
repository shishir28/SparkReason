"""GRPO stability improvements: clipped policy ratio and KL penalty (book chapter 7.4-7.5)."""

import copy

import torch

from spark_reason.evaluation import render_prompt
from spark_reason.grpo import compute_advantages
from spark_reason.rollouts import reward_rlvr, sample_response, sequence_logprob


def compute_clipped_pg_loss(
    new_logps: torch.Tensor,
    old_logps: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    log_ratio = new_logps - old_logps
    policy_ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(
        policy_ratio, min=1.0 - clip_eps, max=1.0 + clip_eps
    )
    adv = advantages.detach()
    unclipped = policy_ratio * adv
    clipped = clipped_ratio * adv
    obj = torch.minimum(unclipped, clipped)
    return -torch.mean(obj), torch.mean(policy_ratio)


def make_ref_model(model: torch.nn.Module, device) -> torch.nn.Module:
    """Create a frozen deep copy of `model` for KL regularization (book chapter 7.5)."""
    ref_model = copy.deepcopy(model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False
    return ref_model


def compute_grpo_loss_with_kl(
    model,
    ref_model,
    tokenizer,
    example: dict,
    device,
    num_rollouts: int = 2,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_p: float = 0.9,
    kl_coeff: float = 0.02,
) -> dict:
    if kl_coeff and ref_model is None:
        raise ValueError("ref_model must be provided when kl_coeff is non-zero")

    if num_rollouts < 2:
        raise ValueError("num_rollouts must be at least 2")

    prompt = render_prompt(example["problem"])
    roll_logps, roll_ref_logps, roll_rewards, samples = [], [], [], []
    was_training = model.training
    model.eval()
    if ref_model is not None:
        ref_model.eval()

    for _ in range(num_rollouts):
        token_ids, prompt_len, text = sample_response(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        if kl_coeff:
            with torch.no_grad():
                ref_logp = sequence_logprob(ref_model, token_ids, prompt_len)
        else:
            ref_logp = None

        reward = reward_rlvr(text, example["answer"])
        logp = sequence_logprob(model, token_ids, prompt_len)
        roll_logps.append(logp)
        roll_rewards.append(reward)

        if kl_coeff:
            roll_ref_logps.append(ref_logp)

        samples.append(
            {
                "text": text,
                "reward": reward,
                "gen_len": token_ids.numel() - prompt_len,
            }
        )

    if was_training:
        model.train()

    rewards = torch.tensor(roll_rewards, device=device)
    advantages = compute_advantages(rewards)
    logps = torch.stack(roll_logps)

    pg_loss = -(advantages.detach() * logps).mean()
    if kl_coeff:
        ref_logps = torch.stack(roll_ref_logps).detach()
        kl_loss = kl_coeff * torch.mean(logps - ref_logps)
    else:
        kl_loss = torch.tensor(0.0, device=logps.device)

    loss = pg_loss + kl_loss

    return {
        "loss": loss.item(),
        "pg_loss": pg_loss.item(),
        "kl_loss": kl_loss.item(),
        "rewards": roll_rewards,
        "advantages": advantages.detach().cpu().tolist(),
        "samples": samples,
        "loss_tensor": loss,
    }
