from collections import Counter

import torch

from spark_reason.evaluation import extract_final_answer
from spark_reason.generation import generate_text_stream_concat_flex
from spark_reason.sampling import generate_text_top_p_stream_cache


def self_consistency_vote(
    model,
    tokenizer,
    prompt,
    device,
    num_samples=10,
    temperature=0.8,
    top_p=0.9,
    max_new_tokens=2048,
    show_progress=True,
    show_long_answer=False,
    seed=None,
) -> dict:
    full_answers, short_answers = [], []

    for i in range(num_samples):
        if seed is not None:
            torch.manual_seed(seed + i + 1)
        answer = generate_text_stream_concat_flex(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            max_new_tokens=max_new_tokens,
            verbose=show_long_answer,
            generate_func=generate_text_top_p_stream_cache,
            temperature=temperature,
            top_p=top_p,
        )
        short = extract_final_answer(answer, fallback="number_then_full")
        full_answers.append(answer)
        short_answers.append(short)

        if show_progress:
            print(f"[Sample {i + 1}/{num_samples}] → {short!r}")

    #  short_answers = ["42", "42","40","42","41","40","42"]
    # counts = {"42": 4,"40": 2,"41": 1}

    counts = Counter(short_answers)
    # groups = {"42": [],"40": [],"41": []}
    groups = {s: [] for s in counts}
    for idx, s in enumerate(short_answers):
        groups[s].append(idx)

    # mc = [("42", 4),("40", 2),("41", 1)]
    mc = counts.most_common()

    if not mc:
        majority_winners, final_answer = [], None
    else:
        top_freq = mc[0][1]
        majority_winners = [s for s, f in mc if f == top_freq]
        final_answer = mc[0][0] if len(majority_winners) == 1 else None

    return {
        "full_answers": full_answers,
        "short_answers": short_answers,
        "counts": dict(counts),
        "groups": groups,
        "majority_winners": majority_winners,
        "final_answer": final_answer,
    }
