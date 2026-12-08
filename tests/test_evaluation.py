import pytest

from spark_reason.evaluation import (
    extract_final_answer,
    get_last_boxed,
    normalize_text,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        # Real base-model output tail from scripts/model_smoke.py.
        (r"**Final Answer:** \[ \boxed{\dfrac{14}{3}} \]", r"\dfrac{14}{3}"),
        (r"\boxed{42}", "42"),
        (r"\boxed{\frac{\sqrt{2}}{2}}", r"\frac{\sqrt{2}}{2}"),  # nested braces
        (r"first \boxed{1}, final \boxed{2}", "2"),  # last box wins
        ("\\boxed \n {7}", "7"),  # whitespace before the brace
        (r"\boxed{}", ""),
        (r"\boxed{a} trailing } text", "a"),  # stray brace after the box
    ],
)
def test_extracts_last_boxed_content(text, expected):
    assert get_last_boxed(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "The answer is 42.",  # no box at all
        r"\boxed 42",  # no opening brace
        r"ends with \boxed",  # nothing after \boxed
        r"\boxed{\frac{1}{2}",  # unbalanced: generation cut off mid-answer
        r"\boxed{1} then \boxed{2",  # last box unbalanced; no fallback to earlier
    ],
)
def test_returns_none_when_no_complete_box(text):
    assert get_last_boxed(text) is None


# --- extract_final_answer ---

ALL_FALLBACKS = pytest.mark.parametrize(
    "fallback", ["number_then_full", "number_only", "none"]
)


@ALL_FALLBACKS
def test_boxed_answer_wins_over_numbers_in_text(fallback):
    # The \dfrac{14}{3} box holds numbers too; the last one ("3") must not leak out.
    text = r"So 3^2 - 2 = 7 and finally \boxed{\dfrac{14}{3}}"
    assert extract_final_answer(text, fallback) == r"\dfrac{14}{3}"


@pytest.mark.parametrize(
    "boxed, expected",
    [
        (r"\boxed{ 14/3. }", "14/3."),  # strips spaces, keeps punctuation (book 3.4)
        (r"\boxed{$5$}", "5"),  # strips inline-math dollars
    ],
)
def test_boxed_answer_is_stripped(boxed, expected):
    assert extract_final_answer(boxed) == expected


@pytest.mark.parametrize(
    "text, fallback, expected",
    [
        ("abc < > 14/3 abc", "number_then_full", "14/3"),
        ("x = 2, y = -0.5", "number_then_full", "-0.5"),  # last number, with sign
        ("about 1.5e3 units", "number_only", "1.5e3"),
        ("no digits here", "number_then_full", "no digits here"),
        ("  $no digits$  ", "number_then_full", "no digits"),
        ("no digits here", "number_only", ""),
        ("the answer is 5", "none", ""),
    ],
)
def test_fallbacks_without_a_box(text, fallback, expected):
    assert extract_final_answer(text, fallback) == expected


def test_default_fallback_is_number_then_full():
    assert extract_final_answer("no digits") == "no digits"
    assert extract_final_answer("then 7") == "7"


def test_unbalanced_box_uses_fallback():
    # Generation cut off mid-box: no complete box, so the last number is used.
    assert extract_final_answer(r"\boxed{\frac{1}{2}") == "2"


@pytest.mark.parametrize("text", [None, ""])
def test_missing_text_returns_empty_string(text):
    assert extract_final_answer(text) == ""


# --- normalize_text ---


@pytest.mark.parametrize(
    "text, expected",
    [
        # Fractions: every way of writing 14/3 lands on the same form.
        (r"\dfrac{14}{3}", "(14)/(3)"),  # real model output
        (r"\tfrac{14}{3}", "(14)/(3)"),
        (r"\frac 14 3", "(14)/(3)"),
        (r"\text{\[\frac{14}{3}\]}", "(14)/(3)"),  # book example
        (r"\(\frac{14}{3}\)", "(14)/(3)"),
        ("$14/3$", "14/3"),
        # Unicode superscripts keep their base (2³ is 8, not 23).
        ("2³", "2**3"),
        ("x²", "x**2"),
        ("(a+b)²", "(a+b)**2"),
        ("x⁻¹", "x**-1"),
        ("x^²", "x**2"),
        # LaTeX exponents and roots.
        ("x^2", "x**2"),
        (r"\sqrt{2}", "sqrt(2)"),
        (r"\sqrt 2", "sqrt(2)"),
        # Degrees and percentages are dropped.
        (r"90^\circ", "90"),
        (r"90^{\circ}", "90"),
        ("90°", "90"),
        (r"50\%", "50"),
        # Number formatting.
        ("1,000", "1000"),
        ("1,234,567", "1234567"),
        ("2 1/2", "2+1/2"),  # mixed number
        # Clutter around the answer.
        ("c. 3", "3"),  # multiple-choice label
        ("B: 7", "7"),
        ("<|im_end|>5", "5"),  # chat special token
        (r"\left(3\right)", "(3)"),
        (r"2 \cdot 3", "2 * 3"),
        (r"2\,000", "2000"),
        (r"\text{Yes}", "yes"),  # unwrap \text, lowercase
    ],
)
def test_normalizes_to_canonical_form(text, expected):
    assert normalize_text(text) == expected


@pytest.mark.parametrize("text", [None, ""])
def test_missing_text_normalizes_to_empty_string(text):
    assert normalize_text(text) == ""


def test_extract_then_normalize_real_model_answer():
    answer = r"**Final Answer:** \[ \boxed{\dfrac{14}{3}} \]"
    assert normalize_text(extract_final_answer(answer)) == "(14)/(3)"
