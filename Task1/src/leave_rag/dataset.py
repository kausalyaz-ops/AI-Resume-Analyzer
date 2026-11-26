from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "golden_dataset.json"


def load_golden_dataset(path: Path = DATASET_PATH) -> list[dict[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if len(data) != 20:
        raise ValueError(f"Expected exactly 20 golden questions; found {len(data)}.")
    required = {"id", "question", "ground_truth"}
    for row in data:
        if not required.issubset(row):
            raise ValueError(f"Golden dataset row is missing fields: {row}")
    return data
