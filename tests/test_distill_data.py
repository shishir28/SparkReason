import pytest
import requests

import spark_reason.distill_data as dd
from spark_reason.distill_data import (
    build_examples,
    compute_length,
    filter_examples_by_max_len,
    format_distilled_answer,
    load_distill_data,
)


# --- load_distill_data ---


def test_load_distill_data_downloads_caches_and_reloads(tmp_path, monkeypatch):
    sample = [
        {
            "problem": "1+1",
            "message_thinking": "add",
            "message_content": r"\boxed{2}",
        }
    ]
    calls = []

    class FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return sample

    def fake_get(url, timeout=30):
        calls.append(url)
        return FakeResp()

    monkeypatch.setattr(requests, "get", fake_get)
    cache_path = tmp_path / "nested" / "distill.json"

    first = load_distill_data(
        local_path=cache_path, partition="deepseek-r1-math-train", save_copy=True
    )
    second = load_distill_data(
        local_path=cache_path, partition="deepseek-r1-math-train", save_copy=True
    )

    assert first == sample
    assert second == sample
    assert cache_path.exists()
    assert len(calls) == 1  # second call used cached file


def test_load_distill_data_falls_back_to_backup_url(tmp_path, monkeypatch):
    sample = [{"problem": "2+2", "message_thinking": "", "message_content": "4"}]
    calls = []

    class FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return sample

    def fail_primary(url, timeout=30):
        calls.append(url)
        if len(calls) == 1:
            raise requests.RequestException("primary down")
        return FakeResp()

    monkeypatch.setattr(requests, "get", fail_primary)
    out = load_distill_data(
        local_path=tmp_path / "backup.json",
        partition="deepseek-r1-math-train",
        save_copy=False,
    )

    assert out == sample
    assert len(calls) == 2
    assert "backblazeb2" in calls[1]
    assert not (tmp_path / "backup.json").exists()


def test_load_distill_data_rejects_invalid_partition(tmp_path):
    with pytest.raises(AssertionError):
        load_distill_data(local_path=tmp_path / "bad.json", partition="not-a-partition")


# --- format_distilled_answer ---


def test_format_distilled_answer_strips_and_wraps():
    entry = {
        "message_thinking": "  Step 1: 1+1=2  ",
        "message_content": "  \\boxed{2}  ",
    }
    assert format_distilled_answer(entry) == "<think>Step 1: 1+1=2</think>\n\n\\boxed{2}"


def test_format_distilled_answer_allows_empty_thinking():
    entry = {"message_thinking": "   ", "message_content": r"\boxed{2}"}
    assert format_distilled_answer(entry) == "<think></think>\n\n\\boxed{2}"


def test_format_distilled_answer_raises_on_empty_content():
    with pytest.raises(ValueError):
        format_distilled_answer({"message_thinking": "work", "message_content": "   "})


# --- build_examples ---


class FakeTokenizer:
    eos_token_id = 999

    def __init__(self, empty=False):
        self.calls = []
        self.empty = empty

    def encode(self, text: str, chat_wrapped: bool = True) -> list[int]:
        self.calls.append((text, chat_wrapped))
        if self.empty:
            return []
        return [1, 2, 3] if chat_wrapped else [10, 20]


def test_build_examples_tokenizes_prompt_answer_and_eos():
    tok = FakeTokenizer()
    data = [
        {
            "problem": "What is 1+1?",
            "message_thinking": "1+1=2",
            "message_content": r"\boxed{2}",
        }
    ]
    examples, skipped = build_examples(data, tok)

    assert skipped == 0
    assert examples == [{"token_ids": [1, 2, 3, 10, 20, 999], "prompt_len": 3}]
    assert len(tok.calls) == 2
    assert "What is 1+1?" in tok.calls[0][0]
    assert tok.calls[0][1] is True
    assert tok.calls[1] == ("<think>1+1=2</think>\n\n\\boxed{2}", False)


def test_build_examples_skips_malformed_entries():
    tok = FakeTokenizer()
    data = [
        {"problem": "ok", "message_thinking": "t", "message_content": "c"},
        {"message_thinking": "t", "message_content": "c"},  # missing problem (KeyError)
        {"problem": "empty", "message_thinking": "t", "message_content": "   "},  # ValueError
        None,  # TypeError
    ]
    examples, skipped = build_examples(data, tok)

    assert len(examples) == 1
    assert skipped == 3


def test_build_examples_skips_too_short_sequences():
    tok = FakeTokenizer(empty=True)  # prompt=[], answer=[] -> token_ids=[999] (len 1 < 2)
    data = [{"problem": "1+1", "message_thinking": "t", "message_content": "2"}]
    examples, skipped = build_examples(data, tok)

    assert examples == []
    assert skipped == 1


# --- compute_length ---


def test_compute_length_total_tokens():
    examples = [
        {"token_ids": list(range(10)), "prompt_len": 8},  # total=10, answer=2
        {"token_ids": list(range(6)), "prompt_len": 1},   # total=6,  answer=5
        {"token_ids": list(range(15)), "prompt_len": 12}, # total=15, answer=3
    ]
    stats = compute_length(examples, answer_only=False)
    assert stats == {
        "avg": 10,  # round(31 / 3) = 10
        "shortest": 6,
        "longest": 15,
        "shortest_idx": 1,
        "longest_idx": 2,
    }


def test_compute_length_answer_only():
    examples = [
        {"token_ids": list(range(10)), "prompt_len": 8},  # answer=2
        {"token_ids": list(range(6)), "prompt_len": 1},   # answer=5
        {"token_ids": list(range(15)), "prompt_len": 12}, # answer=3
    ]
    stats = compute_length(examples, answer_only=True)
    assert stats == {
        "avg": 3,  # round(10 / 3) = 3
        "shortest": 2,
        "longest": 5,
        "shortest_idx": 0,
        "longest_idx": 1,
    }


# --- filter_examples_by_max_len ---


def test_filter_examples_by_max_len_keeps_up_to_boundary():
    ex_short = {"token_ids": [1, 2, 3], "prompt_len": 1}
    ex_exact = {"token_ids": [1, 2, 3, 4, 5], "prompt_len": 2}
    ex_long = {"token_ids": [1, 2, 3, 4, 5, 6], "prompt_len": 2}

    filtered = filter_examples_by_max_len([ex_short, ex_long, ex_exact], max_len=5)
    assert filtered == [ex_short, ex_exact]


def test_filter_examples_by_max_len_all_exceed_returns_empty():
    examples = [{"token_ids": [1, 2, 3], "prompt_len": 1}]
    assert filter_examples_by_max_len(examples, max_len=2) == []
