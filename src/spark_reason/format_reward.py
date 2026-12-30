"""Explicit <think>...</think> format reward and GRPO loss extension (book chapter 7.6)."""

import torch

from spark_reason.grpo import compute_advantages
from spark_reason.rollouts import reward_rlvr, sample_response, sequence_logprob

THINK_TOKEN_ID = 151667
END_THINK_TOKEN_ID = 151668


def render_prompt_with_think_tokens(prompt: str) -> str:
    """Render a math prompt instructing the model to reason inside <think>...</think> tags."""
    template = (
        "You are a helpful math assistant.\n"
        "When solving the problem, first write your reasoning inside <think> "
        "and </think> tags.\n"
        "Then write the final result on a new line in the exact format:\n"
        "\\boxed{ANSWER}\n\n"
        f"Question:\n{prompt}\n\nAnswer:"
    )
    return template


def reward_format(
    token_ids: torch.Tensor,
    prompt_len: int,
    start_think_id: int = THINK_TOKEN_ID,
    end_think_id: int = END_THINK_TOKEN_ID,
) -> float:
    """Return 1.0 if generated tokens contain <think> before </think>, else 0.0."""
    try:
        gen = token_ids[prompt_len:].tolist()
        return float(gen.index(start_think_id) < gen.index(end_think_id))
    except ValueError:
        return 0.0


def compute_grpo_loss_plus_format_reward(
    model,
    tokenizer,
    example: dict,
    device,
    num_rollouts: int = 2,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_p: float = 0.9,
    format_reward_weight: float = 1.0,
    start_think_id: int = THINK_TOKEN_ID,
    end_think_id: int = END_THINK_TOKEN_ID,
) -> dict:
    if num_rollouts < 2:
        raise ValueError("num_rollouts must be at least 2")

    prompt = render_prompt_with_think_tokens(example["problem"])
    roll_logps, roll_rewards, samples = [], [], []
    was_training = model.training
    model.eval()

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

        rlvr_reward = reward_rlvr(text, example["answer"])
        format_reward = reward_format(
            token_ids, prompt_len, start_think_id, end_think_id
        )
        reward = rlvr_reward + format_reward_weight * format_reward
        logp = sequence_logprob(model, token_ids, prompt_len)
        roll_logps.append(logp)
        roll_rewards.append(reward)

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
    loss = pg_loss

    return {
        "loss": loss.item(),
        "pg_loss": pg_loss.item(),
        "rewards": roll_rewards,
        "advantages": advantages.detach().cpu().tolist(),
        "samples": samples,
        "loss_tensor": loss,
    }
