import pytest

import spark_reason.refinement as refinement
from spark_reason.refinement import (
    make_critique_prompt,
    make_refine_prompt,
    self_refinement_loop,
)


def test_make_critique_prompt_structure():
    prompt = make_critique_prompt("What is 2+2?", "It is 5.")
    assert "What is 2+2?" in prompt
    assert "It is 5." in prompt
    assert prompt.endswith("Critique:")


def test_make_refine_prompt_structure():
    prompt = make_refine_prompt("What is 2+2?", "It is 5.", "2+2=4")
    assert "What is 2+2?" in prompt
    assert "It is 5." in prompt
    assert "2+2=4" in prompt
    assert r"\boxed{ANSWER}" in prompt
    assert prompt.endswith("Revised answer:")


def test_self_refinement_accepts_higher_and_rejects_lower(monkeypatch):
    outputs = iter(
        [
            "draft 10",
            "critique 1",
            r"rev1 \boxed{83}",
            "critique 2",
            "rev2 worse",
        ]
    )
    seen_prompts = []

    def fake_generate(**kwargs):
        seen_prompts.append(kwargs["prompt"])
        return next(outputs)

    monkeypatch.setattr(
        refinement, "generate_text_stream_concat_flex", fake_generate
    )

    scores = {"draft 10": 1.0, r"rev1 \boxed{83}": 3.0, "rev2 worse": 0.5}
    scored_prompts = []

    def score_fn(answer, prompt):
        scored_prompts.append(prompt)
        return scores[answer]

    result = self_refinement_loop(
        model=None,
        tokenizer=None,
        raw_prompt="Solve for x.",
        device="cpu",
        iterations=2,
        score_fn=score_fn,
    )

    assert result["final_full"] == r"rev1 \boxed{83}"
    assert result["final_extracted"] == "83"
    assert len(result["steps"]) == 2
    assert result["steps"][0]["iteration"] == 1
    assert result["steps"][0]["score_before"] == 1.0
    assert result["steps"][0]["score_after"] == 3.0
    assert result["steps"][1]["iteration"] == 2
    assert result["steps"][1]["draft_full"] == r"rev1 \boxed{83}"
    assert result["steps"][1]["score_before"] == 3.0
    assert result["steps"][1]["score_after"] == 0.5
    # All scoring calls use the original rendered prompt, not the refine prompt.
    assert len(set(scored_prompts)) == 1
    assert scored_prompts[0] == seen_prompts[0]


def test_self_refinement_accepts_tie_score(monkeypatch):
    outputs = iter(["draft 1", "critique 1", r"revised \boxed{42}"])
    monkeypatch.setattr(
        refinement,
        "generate_text_stream_concat_flex",
        lambda **kwargs: next(outputs),
    )

    result = self_refinement_loop(
        model=None,
        tokenizer=None,
        raw_prompt="Q?",
        device="cpu",
        iterations=1,
        score_fn=lambda answer, prompt: 2.0,
    )

    assert result["final_full"] == r"revised \boxed{42}"
    assert result["final_extracted"] == "42"


def test_self_refinement_without_score_fn_accepts_all_revisions(monkeypatch):
    outputs = iter(["draft 1", "critique 1", "rev 1", "critique 2", "rev 2"])
    monkeypatch.setattr(
        refinement,
        "generate_text_stream_concat_flex",
        lambda **kwargs: next(outputs),
    )

    result = self_refinement_loop(
        model=None,
        tokenizer=None,
        raw_prompt="Q?",
        device="cpu",
        iterations=2,
        score_fn=None,
    )

    assert result["final_full"] == "rev 2"
    assert [s["score_before"] for s in result["steps"]] == [0.0, 0.0]
    assert [s["score_after"] for s in result["steps"]] == [0.0, 0.0]


def test_self_refinement_zero_iterations_and_prompt_suffix(monkeypatch):
    seen_prompts = []

    def fake_generate(**kwargs):
        seen_prompts.append(kwargs["prompt"])
        return r"\boxed{7}"

    monkeypatch.setattr(
        refinement, "generate_text_stream_concat_flex", fake_generate
    )

    result = self_refinement_loop(
        model=None,
        tokenizer=None,
        raw_prompt="Q?",
        device="cpu",
        iterations=0,
        prompt_renderer=lambda s: f"R:{s}",
        prompt_suffix=" Step by step.",
    )

    assert seen_prompts == ["R:Q? Step by step."]
    assert result["final_full"] == r"\boxed{7}"
    assert result["final_extracted"] == "7"
    assert result["steps"] == []
