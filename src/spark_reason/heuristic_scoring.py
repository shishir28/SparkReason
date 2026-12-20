"""Rule-based answer scoring: reward boxed, short answers (book chapter 5)."""

import math

from spark_reason.evaluation import extract_final_answer


# it is called heuristic because it is hand crafted rule of thumb, not a proof of correctness.
#
def heuristic_score(
    answer: str,
    prompt: str | None = None,
    brevity_bonus: float = 500.0,
    boxed_bonus: float = 2.0,
    extract_bonus: float = 1.0,
    fulltext_bonus: float = 0.0, # arbitrary long-form answers are not rewarded
) -> float:
    score = 0
    #strictest-to-loosest
    # boxed_bonus=2.0 is intentionally larger than extract_bonus=1.0
    # so that a cleanly boxed final answer is preferred
    # over one where we can only extract a number.
    extracted_answer = extract_final_answer(answer, fallback="none")
    if extracted_answer:
        score += boxed_bonus
    else:
        extracted_answer = extract_final_answer(answer, fallback="number_only")
        if extracted_answer:
            score += extract_bonus
        else:
            extracted_answer = extract_final_answer(answer, fallback="number_then_full")
            if extracted_answer:
                score += fulltext_bonus

    score += 1.5 * math.exp(-len(answer) / brevity_bonus)

    return score
