import pytest
import torch

from spark_reason import self_consistency
from spark_reason.sampling import generate_text_top_p_stream_cache
from spark_reason.self_consistency import self_consistency_vote


@pytest.fixture
def vote(monkeypatch):
    """Run the vote over canned generations; records each generate call and its seed."""

    def run(answers, **kwargs):
        run.calls, run.seeds = [], []
        remaining = iter(answers)

        def fake_generate(**generate_kwargs):
            run.calls.append(generate_kwargs)
            run.seeds.append(torch.initial_seed())
            return next(remaining)

        monkeypatch.setattr(
            self_consistency, "generate_text_stream_concat_flex", fake_generate
        )
        return self_consistency_vote(
            "model", "tokenizer", "prompt", "cpu", num_samples=len(answers), **kwargs
        )

    return run


def boxed(*answers):
    return [rf"so \boxed{{{a}}}" for a in answers]


def test_majority_wins_with_counts_and_groups(vote):
    answers = boxed(42, 42, 40, 42, 41, 40, 42)
    assert vote(answers) == {
        "full_answers": answers,
        "short_answers": ["42", "42", "40", "42", "41", "40", "42"],
        "counts": {"42": 4, "40": 2, "41": 1},
        "groups": {"42": [0, 1, 3, 6], "40": [2, 5], "41": [4]},
        "majority_winners": ["42"],
        "final_answer": "42",
    }


def test_counts_votes_not_characters(vote):
    # Single-character answers hide the mistake of counting one answer's characters.
    assert vote(boxed(7, 7, 7))["counts"] == {"7": 3}


def test_tie_returns_all_winners_and_no_final_answer(vote):
    result = vote(boxed(1, 2, 3, 1, 2))
    assert result["majority_winners"] == ["1", "2"]
    assert result["final_answer"] is None


def test_no_samples_returns_empty_result(vote):
    assert vote([]) == {
        "full_answers": [],
        "short_answers": [],
        "counts": {},
        "groups": {},
        "majority_winners": [],
        "final_answer": None,
    }


def test_unboxed_answers_fall_back_to_number_then_full_text(vote):
    result = vote(["it is 83", "no idea"])
    assert result["short_answers"] == ["83", "no idea"]


def test_each_sample_gets_its_own_seed(vote):
    vote(boxed(1, 1, 1), seed=10)
    assert vote.seeds == [11, 12, 13]


def test_no_seed_leaves_rng_alone(vote):
    torch.manual_seed(99)
    vote(boxed(1, 1))
    assert vote.seeds == [99, 99]


def test_forwards_generation_settings(vote):
    vote(boxed(1), temperature=0.5, top_p=0.7, max_new_tokens=64, show_long_answer=True)
    assert vote.calls == [
        {
            "model": "model",
            "tokenizer": "tokenizer",
            "prompt": "prompt",
            "device": "cpu",
            "max_new_tokens": 64,
            "verbose": True,
            "generate_func": generate_text_top_p_stream_cache,
            "temperature": 0.5,
            "top_p": 0.7,
        }
    ]


def test_show_progress_prints_each_short_answer(vote, capsys):
    vote(boxed(42, 40), show_progress=False)
    assert capsys.readouterr().out == ""
    vote(boxed(42, 40), show_progress=True)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert "1/2" in lines[0] and "'42'" in lines[0]
    assert "2/2" in lines[1] and "'40'" in lines[1]
