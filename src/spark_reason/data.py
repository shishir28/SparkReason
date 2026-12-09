import json
from pathlib import Path

import requests

# data/ is git-ignored, so the dataset never gets committed.
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
MATH500_URL = (
    "https://raw.githubusercontent.com/rasbt/reasoning-from-scratch/"
    "main/ch03/01_main-chapter-code/math500_test.json"
)


def load_math500_test(
    local_path: Path = DATA_DIR / "math500_test.json", save_copy: bool = True
) -> list[dict]:
    local_path = Path(local_path)

    if local_path.exists():
        with open(local_path, "r") as f:
            data = json.load(f)
        return data
    else:
        r = requests.get(MATH500_URL, timeout=30)
        r.raise_for_status()
        data = r.json()

        if save_copy:
            with open(local_path, "w") as f:
                json.dump(data, f, indent=2)
    return data
