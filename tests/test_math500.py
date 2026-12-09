import json

import pytest
import torch

import spark_reason.math500 as math500_mod
from spark_reason.evaluation import render_prompt
from spark_reason.math500 import evaluate_math500_stream

CPU = torch.device("cpu")

PROBLEMS = [
    {"problem": "Compute 1/2 + 1/6.", "answer": "2/3"},
    {"problem": "What is 28/6 reduced?", "answer": r"\frac{14}{3}"},
    {"problem": "What is 2+2?", "answer": "4"},
]
# Canned model outputs: right, right (different form), wrong.
OUTPUTS = {
    "Compute 1/2 + 1/6.": r"Add them. \boxed{\dfrac{2}{3}}",
    "What is 28/6 reduced?": r"\boxed{14/3}",
    "What is 2+2?": r"Surely \boxed{5}",
}


@pytest.fixture
def fake_generate(monkeypatch):
    """Replace generation with canned answers so no model or tokenizer is needed."""
    calls = []

    def generate(model, tokenizer, prompt, device, max_new_tokens, verbose):
        calls.append(dict(prompt=prompt, device=device, max_new_tokens=max_new_tokens))
        problem = prompt.split("Question:\n")[1].split("\n\nAnswer:")[0]
        return OUTPUTS[problem]

    monkeypatch.setattr(math500_mod, "generate_text_stream_concat", generate)
    return calls


def run(tmp_path, data=PROBLEMS, **kwargs):
    out = tmp_path / "log.jsonl"
    result = evaluate_math500_stream(None, None, CPU, data, out_path=out, **kwargs)
    lines = out.read_text(encoding="utf-8").splitlines()
    return result, [json.loads(line) for line in lines]


def test_returns_correct_count_total_and_accuracy(tmp_path, fake_generate):
    (num_correct, num_examples, accuracy), _ = run(tmp_path)
    assert (num_correct, num_examples) == (2, 3)
    assert accuracy == pytest.approx(2 / 3)


def test_logs_one_record_per_problem(tmp_path, fake_generate):
    _, records = run(tmp_path)
    assert [r["index"] for r in records] == [1, 2, 3]
    assert records[0] == {
        "index": 1,
        "problem": "Compute 1/2 + 1/6.",
        "gtruth_answer": "2/3",
        "generated_text": r"Add them. \boxed{\dfrac{2}{3}}",
        "extracted": r"\dfrac{2}{3}",
        "correct": True,
    }
    assert [r["correct"] for r in records] == [True, True, False]


def test_log_keeps_non_ascii_readable(tmp_path, fake_generate, monkeypatch):
    monkeypatch.setitem(OUTPUTS, "What is 2+2?", r"θ is \boxed{4}")
    run(tmp_path)
    assert "θ" in (tmp_path / "log.jsonl").read_text(encoding="utf-8")


def test_sends_rendered_prompt_and_settings_to_generator(tmp_path, fake_generate):
    run(tmp_path, max_new_tokens=64)
    assert [c["prompt"] for c in fake_generate] == [
        render_prompt(p["problem"]) for p in PROBLEMS
    ]
    assert all(c["max_new_tokens"] == 64 and c["device"] == CPU for c in fake_generate)


def test_empty_dataset_gives_zero_accuracy_and_empty_log(tmp_path, fake_generate):
    result, records = run(tmp_path, data=[])
    assert result == (0, 0, 0.0)
    assert records == []


def test_default_log_path_uses_device_name(tmp_path, fake_generate, monkeypatch):
    monkeypatch.setattr(math500_mod, "OUTPUTS_DIR", tmp_path)
    evaluate_math500_stream(None, None, torch.device("cuda:0"), PROBLEMS[:1])
    # ':' is replaced so the filename is valid on every OS.
    assert (tmp_path / "math500-cuda-0.jsonl").exists()


def test_prints_summary(tmp_path, fake_generate, capsys):
    run(tmp_path)
    out = capsys.readouterr().out
    assert "Accuracy: 66.7% (2/3)" in out
    assert str(tmp_path / "log.jsonl") in out


def test_verbose_prints_per_problem_details(tmp_path, fake_generate, capsys):
    run(tmp_path, verbose=True)
    out = capsys.readouterr().out
    assert "Expected: 2/3" in out
    assert "Correct so far: 2/3" in out
