import math

import pytest

from spark_reason.heuristic_scoring import heuristic_score


def brevity(text: str, brevity_bonus: float = 500.0) -> float:
    return 1.5 * math.exp(-len(text) / brevity_bonus)


@pytest.mark.parametrize(
    "answer, expected_bonus",
    [
        (r"So the answer is \boxed{83}", 2.0),
        ("So the answer is 83", 1.0),
        ("So the answer is eighty-three", 0.0),
    ],
)
def test_format_tiers_match_formula(answer, expected_bonus):
    expected = expected_bonus + brevity(answer)
    assert heuristic_score(answer) == pytest.approx(expected)


def test_boxed_beats_number_beats_plain_at_equal_length():
    boxed = r"\boxed{42}"
    number = "result: 42"
    plain = "result: ok"
    assert len(boxed) == len(number) == len(plain)
    assert heuristic_score(boxed) > heuristic_score(number) > heuristic_score(plain)


def test_shorter_answer_scores_higher_in_same_tier():
    short = r"\boxed{83}"
    long = "step by step " * 40 + r"\boxed{83}"
    assert heuristic_score(short) > heuristic_score(long)


def test_larger_brevity_bonus_decays_slower():
    answer = "x" * 200 + r" \boxed{1}"
    assert heuristic_score(answer, brevity_bonus=1000.0) > heuristic_score(
        answer, brevity_bonus=100.0
    )


def test_custom_bonuses_are_applied():
    # Non-zero fulltext_bonus checks the third branch (default 0.0 hides it).
    boxed = r"\boxed{7}"
    number = "it is 7"
    plain = "no digits"
    assert heuristic_score(boxed, boxed_bonus=5.0) == pytest.approx(
        5.0 + brevity(boxed)
    )
    assert heuristic_score(number, extract_bonus=3.0) == pytest.approx(
        3.0 + brevity(number)
    )
    assert heuristic_score(plain, fulltext_bonus=0.5) == pytest.approx(
        0.5 + brevity(plain)
    )


def test_prompt_argument_is_ignored():
    answer = r"\boxed{83}"
    assert heuristic_score(answer=answer, prompt="What is x?") == heuristic_score(
        answer
    )


def test_empty_box_falls_back_to_number_then_fulltext():
    with_number = r"we got 42 \boxed{}"
    without_number = r"nothing \boxed{}"
    assert heuristic_score(with_number) == pytest.approx(1.0 + brevity(with_number))
    assert heuristic_score(without_number, fulltext_bonus=0.5) == pytest.approx(
        0.5 + brevity(without_number)
    )


def test_empty_string_gets_only_brevity_reward():
    # Book behavior: "" gets 1.5 from exp(0) and no fulltext_bonus.
    assert heuristic_score("", fulltext_bonus=0.5) == pytest.approx(1.5)


def test_ignores_correctness():
    assert heuristic_score(r"\boxed{83}") == heuristic_score(r"\boxed{99}")
