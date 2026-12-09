import pytest
import sympy

from spark_reason.evaluation import (
    equality_check,
    extract_final_answer,
    get_last_boxed,
    grade_answer,
    normalize_text,
    render_prompt,
    split_into_parts,
    sympy_parser,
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


# --- sympy_parser ---

x, y = sympy.symbols("x y")


@pytest.mark.parametrize(
    "expr, expected",
    [
        ("28/6", sympy.Rational(14, 3)),  # book example: reduces the fraction
        ("(14)/(3)", sympy.Rational(14, 3)),  # normalize_text's output form
        ("2+3", 5),  # evaluate=True simplifies constants
        ("0.5", sympy.Float(0.5)),
        ("2y", 2 * y),  # implicit multiplication
        ("2(x+1)", 2 * x + 2),
        ("x**2", x**2),
        ("sqrt(2)", sympy.sqrt(2)),
        ("2**-1", sympy.Rational(1, 2)),
    ],
)
def test_parses_normalized_answers(expr, expected):
    assert sympy_parser(expr) == expected


def test_tuple_answers_parse_to_python_tuple():
    # Section 3.7's split_into_parts handles tuples; here they just must not crash.
    assert sympy_parser("(14/3, 2/3)") == (sympy.Rational(14, 3), sympy.Rational(2, 3))


@pytest.mark.parametrize(
    "expr",
    [
        None,
        "",
        "((garbage",  # unbalanced parens
        "2 +* 3",  # syntax error
        "x" * 2001,  # over the length cap
    ],
)
def test_unparseable_input_returns_none(expr):
    assert sympy_parser(expr) is None


def test_length_cap_is_inclusive_at_2000():
    assert sympy_parser("1" * 2000) == int("1" * 2000)


@pytest.mark.xfail(
    strict=True,
    reason="parse_expr evals Python; add an `if '__' in expr: return None` guard",
)
def test_rejects_python_code_in_model_output():
    # Harmless probe: survives normalize_text and would run os.getcwd().
    assert sympy_parser(normalize_text("__import__('os').getcwd()")) is None


# --- equality_check ---


@pytest.mark.parametrize(
    "gtruth, pred",
    [
        ("13/4.", "(13)/(4)"),  # book: trailing punctuation ignored
        ("0.5", "(1)/(2)"),  # book: decimal equals fraction
        ("28/6", r"\dfrac{14}{3}"),  # unreduced fraction
        ("x^2+2x+1", "(x+1)^2"),  # symbolic, not just numeric
        (r"2\sqrt{2}", "sqrt(8)"),
        ("1,000", "1000"),
        ("yes", "Yes"),  # exact match after normalization, no parsing needed
    ],
)
def test_equivalent_answers_are_equal(gtruth, pred):
    assert equality_check(normalize_text(gtruth), normalize_text(pred))


@pytest.mark.parametrize(
    "gtruth, pred",
    [
        ("14/3", "15/3"),  # book negative example
        ("0.333", "(1)/(3)"),  # close is not equal
        ("x+1", "x-1"),
        ("5", ""),  # model gave no answer
        ("5", "((garbage"),  # prediction fails to parse
        ("x>1", "5"),  # relation minus number raises TypeError
    ],
)
def test_different_answers_are_not_equal(gtruth, pred):
    assert not equality_check(normalize_text(gtruth), normalize_text(pred))


@pytest.mark.parametrize("gtruth, pred", [(None, None), ("5", None), (None, "5")])
def test_none_is_never_equal(gtruth, pred):
    # Stricter than the book, where None == None would grade as correct.
    assert equality_check(gtruth, pred) is False


def test_tuples_are_not_equality_checks_job():
    # equality_check compares single expressions; grade_answer splits tuples first.
    assert not equality_check(
        normalize_text("(14/3, 2/3)"), normalize_text("(14/3, 4/6)")
    )


# --- split_into_parts ---


@pytest.mark.parametrize(
    "text, expected",
    [
        ("(1, 2)", ["1", "2"]),
        ("[a, b, c]", ["a", "b", "c"]),
        ("( 1 , 2 )", ["1", "2"]),  # parts are stripped
        ("((14)/(3), (2)/(3))", ["(14)/(3)", "(2)/(3)"]),  # normalize_text output
    ],
)
def test_splits_tuples_and_lists(text, expected):
    assert split_into_parts(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "5",
        "(14)/(3)",  # parentheses but no comma
        "(1 2)",
        "()",
        "1, 2",  # comma but no brackets
        "(1,)",  # empty part: keep whole rather than drop it
        "(,)",
    ],
)
def test_non_tuples_stay_whole(text):
    assert split_into_parts(text) == [text]


@pytest.mark.parametrize("text", [None, ""])
def test_missing_text_gives_no_parts(text):
    assert split_into_parts(text) == []


def test_tuple_from_model_answer_end_to_end():
    assert split_into_parts(normalize_text(r"(\frac{14}{3}, \frac{2}{3})")) == [
        "(14)/(3)",
        "(2)/(3)",
    ]


# Known limitations shared with the book (listing 3.9); pinned so a change is noticed.


def test_bracket_type_is_ignored():
    # Intervals (0, 1] and [0, 1] split identically, so they would grade as equal.
    assert split_into_parts("(0, 1]") == split_into_parts("[0, 1]") == ["0", "1"]


def test_nested_tuples_split_on_every_comma():
    assert split_into_parts("(1, (2, 3))") == ["1", "(2", "3)"]


# --- grade_answer ---


@pytest.mark.parametrize(
    "pred, gtruth, expected",
    [
        # Book listing 3.11, cases check_1 to check_16.
        ("3/4", r"\frac{3}{4}", True),
        ("(3)/(4)", r"3/4", True),
        (r"\frac{\sqrt{8}}{2}", "sqrt(2)", True),
        (r"\( \frac{1}{2} + \frac{1}{6} \)", "2/3", True),
        ("(1, 2)", r"(1,2)", True),
        ("(2, 1)", "(1, 2)", False),  # order matters
        ("(1, 2, 3)", "(1, 2)", False),  # part count must match
        ("0.5", "1/2", True),
        ("0.3333333333", "1/3", False),
        ("1,234/2", "617", True),
        (r"\text{2/3}", "2/3", True),
        ("50%", "1/2", False),
        (r"2\cdot 3/4", "3/2", True),
        (r"90^\circ", "90", True),
        (r"\left(\frac{3}{4}\right)", "3/4", True),
        (r"2²", "2**2", True),
        # Book worked examples.
        ("14/3", r"\frac{14}{3}", True),
        (r"(14/3, 2/3)", "(14/3, 4/6)", True),  # tuples compared part by part
    ],
)
def test_book_grading_cases(pred, gtruth, expected):
    assert grade_answer(pred, gtruth) is expected


@pytest.mark.parametrize(
    "pred, gtruth",
    [(None, "5"), ("5", None), (None, None), ("", "5"), ("", ""), ("5", "")],
)
def test_missing_answer_is_wrong(pred, gtruth):
    assert grade_answer(pred, gtruth) is False


def test_full_pipeline_on_real_model_output():
    model_output = r"**Final Answer:** \[ \boxed{\dfrac{14}{3}} \]"
    assert grade_answer(extract_final_answer(model_output), "14/3")
    assert not grade_answer(extract_final_answer(model_output), "15/3")


# --- render_prompt ---

BOOK_PROMPT = (
    "You are a helpful math assistant.\n"
    "Answer the question and write the final result on a new line as:\n"
    "\\boxed{ANSWER}\n\n"
    "Question:\nWhat is 1+1?\n\nAnswer:"
)


def test_matches_book_template_exactly():
    # Pinned: small models are wording-sensitive, so drift breaks comparability
    # with the book's accuracy numbers (listing 3.13).
    assert render_prompt("What is 1+1?") == BOOK_PROMPT


def test_ends_at_answer_with_no_trailing_whitespace():
    assert render_prompt("x").endswith("\n\nAnswer:")


@pytest.mark.parametrize(
    "problem",
    [
        r"If $a+b=3$ and $ab=\tfrac{13}{6}$, what is $a^2+b^2$?",  # braces, backslashes
        "Line one.\nLine two.",  # multi-line problems
        "{prompt} {ANSWER}",  # format-like text must not be re-interpolated
    ],
)
def test_inserts_problem_verbatim(problem):
    assert f"Question:\n{problem}\n\nAnswer:" in render_prompt(problem)
