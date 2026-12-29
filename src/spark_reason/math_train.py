"""Load the MATH training subset (full MATH minus MATH-500) (book chapter 6.4)."""

import json
from pathlib import Path

import requests

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
MATH_TRAIN_URL = (
    "https://raw.githubusercontent.com/rasbt/"
    "math_full_minus_math500/refs/heads/main/"
    "math_full_minus_math500.json"
)
MATH_TRAIN_BACKUP_URL = (
    "https://f001.backblazeb2.com/file/reasoning-from-scratch/"
    "MATH/math_full_minus_math500.json"
)


def load_math_train(
    local_path: Path = DATA_DIR / "math_train.json", save_copy: bool = True
) -> list[dict]:
    """Load the MATH training dataset, downloading and caching it if missing."""
    local_path = Path(local_path)

    if local_path.exists():
        with local_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        try:
            r = requests.get(MATH_TRAIN_URL, timeout=30)
            r.raise_for_status()
        except requests.RequestException:
            r = requests.get(MATH_TRAIN_BACKUP_URL, timeout=30)
            r.raise_for_status()

        data = r.json()
        if save_copy:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            with local_path.open("w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
    return data

