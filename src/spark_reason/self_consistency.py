"""Self-consistency: sample several answers, majority-vote the final one (book 4.6)."""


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
    """Generate num_samples answers and return the most frequent final answer.

    Args:
        seed: if set, sample i uses torch.manual_seed(seed + i + 1) for repeatability.
        show_progress: print each sample's extracted answer.
        show_long_answer: stream each full generation (verbose).

    Returns:
        dict with keys:
            full_answers: list[str], raw generations
            short_answers: list[str], extract_final_answer of each
            counts: dict[str, int], votes per short answer
            groups: dict[str, list[int]], sample indices per short answer
            majority_winners: list[str], all answers tied at the top count
            final_answer: str | None, the winner, or None on a tie / no samples
    """
    # TODO: loop num_samples: optional seed, then generate_text_stream_concat_flex
    #       with generate_func=generate_text_top_p_stream_cache, temperature, top_p
    # TODO: extract_final_answer(answer, fallback="number_then_full") per sample
    # TODO: collections.Counter over short answers; build groups
    # TODO: majority_winners = answers tied for most_common count;
    #       final_answer only if exactly one winner
    raise NotImplementedError
