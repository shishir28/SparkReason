import json
import time
from pathlib import Path

import torch
from tqdm import tqdm

from spark_reason.evaluation import extract_final_answer, grade_answer, render_prompt
from spark_reason.generation import generate_text_stream_concat

# outputs/ is git-ignored, so per-run logs never get committed.
OUTPUTS_DIR = Path(__file__).resolve().parents[2] / "outputs"


def evaluate_math500_stream(
    model: torch.nn.Module,
    tokenizer,
    device: torch.device,
    math_data: list[dict],
    out_path: Path | None = None,
    max_new_tokens: int = 512,
    verbose: bool = False,
) -> tuple[int, int, float]:
    if out_path is None:
        dev_name = str(device).replace(":", "-")
        out_path = OUTPUTS_DIR / f"math500-{dev_name}.jsonl"

    num_examples = len(math_data)
    num_correct = 0
    start_time = time.time()

    with open(out_path, "w", encoding="utf-8") as f:
        progress = tqdm(math_data, desc="Evaluating Math500", disable=verbose)
        for i, row in enumerate(progress, start=1):
            prompt = render_prompt(row["problem"])
            gen_text = generate_text_stream_concat(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                device=device,
                max_new_tokens=max_new_tokens,
                verbose=verbose,
            )

            extracted = extract_final_answer(gen_text)

            is_correct = grade_answer(extracted, row["answer"])
            num_correct += int(is_correct)

            record = {
                "index": i,
                "problem": row["problem"],
                "gtruth_answer": row["answer"],
                "generated_text": gen_text,
                "extracted": extracted,
                "correct": is_correct,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            progress.set_postfix(acc=f"{num_correct / i:.0%}")

            if verbose:
                print(
                    f"\nExtracted: {extracted}\n"
                    f"Expected: {row['answer']}\n"
                    f"Correct so far: {num_correct}/{i}\n{'-' * 50}"
                )

    seconds_elapsed = time.time() - start_time
    accuracy = num_correct / num_examples if num_examples > 0 else 0.0
    print(f"\nAccuracy: {accuracy * 100:.1f}% ({num_correct}/{num_examples})")
    print(f"Time elapsed: {seconds_elapsed:.2f} seconds")
    print(f"Log saved to: {out_path}")

    return num_correct, num_examples, accuracy
