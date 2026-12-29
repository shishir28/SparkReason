import pytest
import torch
from reasoning_from_scratch.qwen3 import Qwen3Model

from spark_reason.rollouts import reward_rlvr, sample_response, sequence_logprob


class FakeTokenizer:
    def __init__(self, prompt_ids: list[int], vocab: dict[int, str], eos_token_id=None):
        self._prompt_ids = prompt_ids
        self._vocab = vocab
        self.eos_token_id = eos_token_id

    def encode(self, text: str) -> list[int]:
        return list(self._prompt_ids)

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self._vocab[i] for i in token_ids)


class ScriptedModel(torch.nn.Module):
    """Stand-in LLM that emits sharp logits selecting each scripted token in turn."""

    cfg = {"n_layers": 2}

    def __init__(
        self,
        next_tokens: list[int],
        vocab_size: int = 8,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self._next_tokens = next_tokens
        self._vocab_size = vocab_size
        self._dtype = dtype
        self.reset_calls = 0
        self.forward_calls = 0

    def reset_kv_cache(self):
        self.reset_calls += 1

    def forward(self, token_ids: torch.Tensor, cache=None) -> torch.Tensor:
        idx = min(self.forward_calls, len(self._next_tokens) - 1)
        target = self._next_tokens[idx]
        self.forward_calls += 1

        logits = torch.full(
            (token_ids.shape[0], token_ids.shape[1], self._vocab_size),
            -100.0,
            dtype=self._dtype,
            device=token_ids.device,
        )
        logits[:, -1, target] = 100.0
        return logits


class TrainableFixedLogitsModel(torch.nn.Module):
    """Differentiable stand-in LLM whose logits are a trainable parameter."""

    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self.logits = torch.nn.Parameter(logits.clone())

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        seq_len = token_ids.shape[1]
        return self.logits[:seq_len].unsqueeze(0)


# --- sample_response ---


def test_sample_response_returns_full_ids_prompt_len_and_decoded_text():
    tokenizer = FakeTokenizer(
        prompt_ids=[0, 1],
        vocab={0: "P", 1: "Q", 2: "a", 3: "b", 4: "c"},
        eos_token_id=7,
    )
    model = ScriptedModel([2, 3, 4])

    full_ids, prompt_len, text = sample_response(
        model, tokenizer, "prompt", device="cpu", max_new_tokens=3
    )

    assert torch.equal(full_ids, torch.tensor([0, 1, 2, 3, 4]))
    assert prompt_len == 2
    assert text == "abc"
    assert model.reset_calls == 1
    assert model.forward_calls == 3  # 1 prefill + 2 decode steps (no wasted last pass)


def test_sample_response_stops_on_eos_and_keeps_eos_token():
    tokenizer = FakeTokenizer(
        prompt_ids=[0, 1],
        vocab={0: "P", 1: "Q", 2: "x", 5: "<eos>", 3: "y"},
        eos_token_id=5,
    )
    model = ScriptedModel([2, 5, 3])

    full_ids, prompt_len, text = sample_response(
        model, tokenizer, "prompt", device="cpu", max_new_tokens=10
    )

    assert torch.equal(full_ids, torch.tensor([0, 1, 2, 5]))
    assert prompt_len == 2
    assert text == "x<eos>"
    assert model.forward_calls == 2


def test_sample_response_zero_max_new_tokens():
    tokenizer = FakeTokenizer(prompt_ids=[0, 1, 2], vocab={0: "a", 1: "b", 2: "c"})
    model = ScriptedModel([3])

    full_ids, prompt_len, text = sample_response(
        model, tokenizer, "prompt", device="cpu", max_new_tokens=0
    )

    assert torch.equal(full_ids, torch.tensor([0, 1, 2]))
    assert prompt_len == 3
    assert text == ""


def test_sample_response_handles_bfloat16_logits():
    tokenizer = FakeTokenizer(prompt_ids=[0, 1], vocab={2: "a", 3: "b"})
    model = ScriptedModel([2, 3], dtype=torch.bfloat16)

    full_ids, prompt_len, text = sample_response(
        model, tokenizer, "prompt", device="cpu", max_new_tokens=2
    )

    assert torch.equal(full_ids, torch.tensor([0, 1, 2, 3]))
    assert prompt_len == 2
    assert text == "ab"


def test_sample_response_works_with_tiny_qwen3_kv_cache():
    torch.manual_seed(0)
    cfg = {
        "vocab_size": 32,
        "context_length": 64,
        "emb_dim": 16,
        "n_heads": 2,
        "n_layers": 2,
        "hidden_dim": 32,
        "head_dim": 8,
        "qk_norm": True,
        "n_kv_groups": 1,
        "rope_base": 10_000.0,
        "dtype": torch.float32,
    }
    model = Qwen3Model(cfg)
    tokenizer = FakeTokenizer(
        prompt_ids=[1, 2, 3],
        vocab={i: f"{i}," for i in range(32)},
        eos_token_id=None,
    )

    full_ids, prompt_len, text = sample_response(
        model, tokenizer, "p", device="cpu", max_new_tokens=5, temperature=0.8, top_p=0.9
    )

    assert prompt_len == 3
    assert full_ids.shape == (8,)
    assert len(text.strip(",").split(",")) == 5


# --- reward_rlvr ---


@pytest.mark.parametrize(
    "answer_text, ground_truth, expected",
    [
        (r"Therefore, the answer is \boxed{42}.", "42", 1.0),
        (r"Simplifying gives \boxed{\frac{2}{4}}.", "0.5", 1.0),
        (r"Wrong work leads to \boxed{41}.", "42", 0.0),
        ("The final answer is 42.", "42", 0.0),  # requires \boxed{}
        (r"\boxed{}", "42", 0.0),
        ("", "42", 0.0),
        (None, "42", 0.0),
        (r"First \boxed{10}, wait actually \boxed{42}.", "42", 1.0),
        (r"The pair is \boxed{(1, 2)}.", "(1, 2)", 1.0),
        (r"Unclosed \boxed{42", "42", 0.0),
    ],
)
def test_reward_rlvr(answer_text, ground_truth, expected):
    reward = reward_rlvr(answer_text, ground_truth)
    assert isinstance(reward, float)
    assert reward == expected


# --- sequence_logprob ---


LOGITS_5X4 = torch.tensor(
    [
        [2.0, 1.0, 0.0, -1.0],  # pos 0 -> predicts token 1 (prompt, ignored)
        [-1.0, 0.5, 1.0, 2.0],  # pos 1 (last prompt) -> predicts token 2 (gen 0)
        [0.3, -0.2, 2.0, 1.0],  # pos 2 -> predicts token 3 (gen 1)
        [1.5, 0.0, -0.5, 0.5],  # pos 3 -> predicts token 4 (gen 2)
        [0.1, 0.2, 0.3, 0.4],   # pos 4 -> unused final position
    ],
    dtype=torch.float32,
)


def test_sequence_logprob_sums_only_generated_tokens():
    model = TrainableFixedLogitsModel(LOGITS_5X4)
    token_ids = torch.tensor([0, 1, 2, 3, 1])  # prompt=[0, 1], generated=[2, 3, 1]

    result = sequence_logprob(model, token_ids, prompt_len=2)

    lp0 = torch.log_softmax(LOGITS_5X4[1], dim=-1)[2]
    lp1 = torch.log_softmax(LOGITS_5X4[2], dim=-1)[3]
    lp2 = torch.log_softmax(LOGITS_5X4[3], dim=-1)[1]
    expected = (lp0 + lp1 + lp2).item()

    assert result.shape == ()
    assert result.dtype == torch.float32
    assert result.item() == pytest.approx(expected)


def test_sequence_logprob_is_differentiable():
    model = TrainableFixedLogitsModel(LOGITS_5X4)
    token_ids = torch.tensor([0, 1, 2, 3, 1])

    logp = sequence_logprob(model, token_ids, prompt_len=2)
    assert logp.requires_grad

    logp.backward()
    assert model.logits.grad is not None
    # Prompt prediction row (0) and final unused row (4) must have zero gradient
    assert torch.all(model.logits.grad[0] == 0)
    assert torch.all(model.logits.grad[4] == 0)
    # Generated-token prediction rows (1, 2, 3) must have non-zero gradients
    assert model.logits.grad[1:4].abs().sum() > 0


def test_sequence_logprob_upcasts_bfloat16_to_float32():
    model_f32 = TrainableFixedLogitsModel(LOGITS_5X4)
    model_bf16 = TrainableFixedLogitsModel(LOGITS_5X4.to(torch.bfloat16))
    token_ids = torch.tensor([0, 1, 2, 3, 1])

    lp_f32 = sequence_logprob(model_f32, token_ids, prompt_len=2)
    lp_bf16 = sequence_logprob(model_bf16, token_ids, prompt_len=2)

    assert lp_bf16.dtype == torch.float32
    assert lp_bf16.item() == pytest.approx(lp_f32.item(), abs=2e-2)


def test_sequence_logprob_empty_generation_returns_zero():
    model = TrainableFixedLogitsModel(LOGITS_5X4)
    token_ids = torch.tensor([0, 1])  # prompt_len == len(token_ids)

    logp = sequence_logprob(model, token_ids, prompt_len=2)
    assert logp.shape == ()
    assert logp.item() == pytest.approx(0.0)


def test_sequence_logprob_ignores_prompt_logits():
    logits_a = LOGITS_5X4.clone()
    logits_b = LOGITS_5X4.clone()
    logits_b[0] = torch.tensor([-50.0, 50.0, 0.0, 0.0])  # only prompt position changed

    token_ids = torch.tensor([0, 1, 2, 3, 1])
    lp_a = sequence_logprob(TrainableFixedLogitsModel(logits_a), token_ids, prompt_len=2)
    lp_b = sequence_logprob(TrainableFixedLogitsModel(logits_b), token_ids, prompt_len=2)

    assert lp_a.item() == pytest.approx(lp_b.item())


def test_sample_response_to_sequence_logprob_backward_on_tiny_qwen3():
    torch.manual_seed(0)
    cfg = {
        "vocab_size": 32,
        "context_length": 64,
        "emb_dim": 16,
        "n_heads": 2,
        "n_layers": 2,
        "hidden_dim": 32,
        "head_dim": 8,
        "qk_norm": True,
        "n_kv_groups": 1,
        "rope_base": 10_000.0,
        "dtype": torch.float32,
    }
    model = Qwen3Model(cfg)
    tokenizer = FakeTokenizer(
        prompt_ids=[1, 2, 3],
        vocab={i: f"{i}," for i in range(32)},
        eos_token_id=None,
    )

    full_ids, prompt_len, _ = sample_response(
        model, tokenizer, "p", device="cpu", max_new_tokens=4
    )
    logp = sequence_logprob(model, full_ids, prompt_len)
    assert logp.item() <= 0.0
    logp.backward()

    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert any(g.abs().sum().item() > 0 for g in grads)
