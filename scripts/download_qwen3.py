"""Download the book's pre-converted Qwen3-0.6B weights and tokenizer.

Source: https://huggingface.co/rasbt/qwen3-from-scratch
Usage:  uv run python scripts/download_qwen3.py [base|reasoning]
"""

import sys
from pathlib import Path

from reasoning_from_scratch.qwen3 import download_qwen3_small

# models/ is git-ignored, so weights and tokenizer never get committed.
OUT_DIR = Path(__file__).resolve().parent.parent / "models" / "qwen3"


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else "base"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    download_qwen3_small(kind=kind, out_dir=str(OUT_DIR))
    for f in sorted(OUT_DIR.iterdir()):
        print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
