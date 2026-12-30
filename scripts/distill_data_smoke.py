"""Smoke script for Chapter 8 distillation dataset preparation (book 8.3-8.4).

Downloads/caches a teacher distillation partition under data/, tokenizes it with
the reasoning tokenizer, reports length stats, and filters by max_len.

Usage: uv run python scripts/distill_data_smoke.py [partition] [max_len]
"""

import sys

from spark_reason.distill_data import (
    build_examples,
    compute_length,
    filter_examples_by_max_len,
    load_distill_data,
)
from spark_reason.model import load_reasoning_tokenizer


def _print_length_stats(label: str, stats: dict[str, int]) -> None:
    print(f"\n{label}:")
    print(f"  Average:  {stats['avg']} tokens")
    print(f"  Shortest: {stats['shortest']} tokens (index {stats['shortest_idx']})")
    print(f"  Longest:  {stats['longest']} tokens (index {stats['longest_idx']})")


def main():
    partition = sys.argv[1] if len(sys.argv) > 1 else "deepseek-r1-math-train"
    max_len = int(sys.argv[2]) if len(sys.argv) > 2 else 2048

    data = load_distill_data(partition=partition)
    print(f"Partition: {partition}")
    print(f"Raw entries: {len(data)}")

    tokenizer = load_reasoning_tokenizer()
    examples, skipped = build_examples(data, tokenizer)
    print(f"Tokenized examples: {len(examples)} (skipped: {skipped})")

    if not examples:
        return

    _print_length_stats("Total length (prompt + answer + EOS)", compute_length(examples))
    _print_length_stats(
        "Answer-only length", compute_length(examples, answer_only=True)
    )

    filtered = filter_examples_by_max_len(examples, max_len=max_len)
    print(
        f"\nFiltered (max_len={max_len}): {len(filtered)}/{len(examples)} kept "
        f"({len(examples) - len(filtered)} dropped)"
    )
    if filtered:
        _print_length_stats(
            f"Filtered total length (<= {max_len})", compute_length(filtered)
        )


if __name__ == "__main__":
    main()
