"""Load, format, tokenize, and filter teacher reasoning traces for distillation (book chapter 8.3-8.4)."""

import json
from pathlib import Path

import requests

from spark_reason.evaluation import render_prompt

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
VALID_PARTITIONS = (
    "deepseek-r1-math-train",
    "deepseek-r1-math500",
    "qwen3-235b-a22b-math-train",
    "qwen3-235b-a22b-math500",
)


def load_distill_data(
    local_path: str | Path | None = None,
    partition: str = "deepseek-r1-math-train",
    save_copy: bool = True,
) -> list[dict]:
    """Load a distilled MATH dataset partition, downloading and caching under data/ if missing."""
    if local_path is None:
        local_path = DATA_DIR / f"{partition}.json"

    local_path = Path(local_path)
    url = (
        "https://huggingface.co/datasets/rasbt/math_distill"
        "/resolve/main/data/"
        f"{partition}.json"
    )
    backup_url = (
        "https://f001.backblazeb2.com/file/reasoning-from-scratch/"
        f"MATH/{partition}.json"
    )

    if local_path.exists():
        with local_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        size_kb = local_path.stat().st_size / 1e3
        print(f"{local_path}: {size_kb:.1f} KB (cached)")
        return data

    assert partition in VALID_PARTITIONS

    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
    except requests.RequestException:
        r = requests.get(backup_url, timeout=30)
        r.raise_for_status()

    data = r.json()

    if save_copy:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        with local_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    return data


def format_distilled_answer(entry: dict) -> str:
    """Format a dataset entry as '<think>{thinking}</think>\\n\\n{content}'."""
    content = str(entry["message_content"]).strip()
    if not content:
        raise ValueError("Missing message content")

    thinking = str(entry["message_thinking"]).strip()
    return f"<think>{thinking}</think>\n\n{content}"


def build_examples(data: list[dict], tokenizer) -> tuple[list[dict], int]:
    """Tokenize prompt + distilled answer + EOS into {'token_ids', 'prompt_len'} dicts."""
    examples = []
    skipped = 0
    for entry in data:
        try:
            # Step 1: render and tokenize the prompt
            prompt = render_prompt(entry["problem"])
            prompt_ids = tokenizer.encode(prompt)
            # Step 2: format and tokenize the teacher answer
            target_answer = format_distilled_answer(entry)
            answer_ids = tokenizer.encode(target_answer, chat_wrapped=False)
            # Step 3: concatenate both with EOS
            token_ids = prompt_ids + answer_ids + [tokenizer.eos_token_id]

            if len(token_ids) < 2:
                skipped += 1
                continue
            examples.append({"token_ids": token_ids, "prompt_len": len(prompt_ids)})
        except (KeyError, TypeError, ValueError):
            skipped += 1

    return examples, skipped


def compute_length(
    examples: list[dict], answer_only: bool = False
) -> dict[str, int]:
    """Compute average, shortest, and longest token lengths across `examples`."""
    lengths = []
    for ex in examples:
        total = len(ex["token_ids"])
        length = total - ex["prompt_len"] if answer_only else total
        lengths.append(length)

    average_length = round(sum(lengths) / len(lengths))
    shortest_length = min(lengths)
    longest_length = max(lengths)
    shortest_idx = lengths.index(shortest_length)
    longest_idx = lengths.index(longest_length)

    return {
        "avg": average_length,
        "shortest": shortest_length,
        "longest": longest_length,
        "shortest_idx": shortest_idx,
        "longest_idx": longest_idx,
    }


def filter_examples_by_max_len(
    examples: list[dict], max_len: int = 2048
) -> list[dict]:
    """Return only examples whose total token_ids length is <= max_len."""
    return [ex for ex in examples if len(ex["token_ids"]) <= max_len]
