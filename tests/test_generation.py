import pytest
import torch

from spark_reason.generation import generate_stats, generate_text_basic_stream

VOCAB = 10


class CountingModel(torch.nn.Module):
    """Stand-in LLM: always predicts token id == current sequence length (mod VOCAB)."""

    def __init__(self):
        super().__init__()
        self.seen_lengths = []
        self.grad_enabled = []

    def forward(self, token_ids):
        batch, seq_len = token_ids.shape
        self.seen_lengths.append(seq_len)
        self.grad_enabled.append(torch.is_grad_enabled())
        logits = torch.zeros(batch, seq_len, VOCAB)
        logits[:, -1, seq_len % VOCAB] = 1.0
        return logits


def generate(model, prompt, max_new_tokens, eos_token_id=None):
    return [
        t.item()
        for t in generate_text_basic_stream(model, prompt, max_new_tokens, eos_token_id)
    ]


def test_greedy_picks_argmax_and_excludes_prompt():
    assert generate(CountingModel(), torch.tensor([[7, 7]]), 4) == [2, 3, 4, 5]


def test_yields_one_token_per_step_with_shape_1x1():
    tokens = list(generate_text_basic_stream(CountingModel(), torch.tensor([[0]]), 3))
    assert [t.shape for t in tokens] == [torch.Size([1, 1])] * 3


def test_feeds_growing_sequence_back_into_model():
    model = CountingModel()
    generate(model, torch.tensor([[0, 0, 0]]), 3)
    assert model.seen_lengths == [3, 4, 5]


def test_stops_at_eos_without_yielding_it():
    tokens = generate(CountingModel(), torch.tensor([[0]]), 10, eos_token_id=4)
    assert tokens == [1, 2, 3]


def test_eos_none_runs_to_max_new_tokens():
    assert len(generate(CountingModel(), torch.tensor([[0]]), 5)) == 5


def test_zero_max_new_tokens_yields_nothing():
    model = CountingModel()
    assert generate(model, torch.tensor([[0]]), 0) == []
    assert model.seen_lengths == []


def test_puts_model_in_eval_mode_without_grad():
    model = CountingModel().train()
    generate(model, torch.tensor([[0]]), 2)
    assert not model.training
    assert model.grad_enabled == [False, False]


def test_stats_reports_time_and_throughput(capsys):
    generate_stats(torch.tensor([[1, 2, 3, 4]]), None, start_time=1.0, end_time=3.0)
    out = capsys.readouterr().out
    assert "Elapsed time: 2.00 seconds" in out
    assert "Tokens generated: 4" in out
    assert "Tokens per second: 2.00" in out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_stats_reports_and_resets_cuda_peak_memory(capsys):
    big = torch.empty(256 * 1024**2, dtype=torch.uint8, device="cuda")  # 0.25 GB
    del big
    output = torch.tensor([[1]], device="cuda")  # keep alive so allocation is stable
    generate_stats(output, None, 0.0, 1.0)
    assert "Peak memory allocated on CUDA: 0.25 GB" in capsys.readouterr().out
    # After the reset, the peak drops back to what is currently allocated.
    assert torch.cuda.max_memory_allocated() == torch.cuda.memory_allocated()
