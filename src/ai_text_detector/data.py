"""Dataset loading and label validation."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

TEXT_COLUMN = "text"
LABEL_COLUMN = "generated"

_LABEL_MAP = {
    "0": 0,
    "0.0": 0,
    "human": 0,
    "human-written": 0,
    "human written": 0,
    "written by human": 0,
    "real": 0,
    "1": 1,
    "1.0": 1,
    "ai": 1,
    "ai-generated": 1,
    "ai generated": 1,
    "generated": 1,
    "machine": 1,
    "machine-generated": 1,
}


def normalize_label(value: object) -> int:
    """Map supported dataset labels to 0 (human) or 1 (AI-generated)."""
    if pd.isna(value):
        raise ValueError("The dataset contains a missing class label.")
    if isinstance(value, bool):
        return int(value)
    key = str(value).strip().lower()
    if key in _LABEL_MAP:
        return _LABEL_MAP[key]
    try:
        numeric = float(key)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported label {value!r}. Expected 0/1 or a documented class name."
        ) from exc
    if numeric in (0.0, 1.0):
        return int(numeric)
    raise ValueError(f"Unsupported label {value!r}. Expected 0 or 1.")


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load AI_Human.csv and return validated text/generated columns."""
    csv_path = Path(path).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    try:
        frame = pd.read_csv(csv_path)
    except Exception as exc:
        raise ValueError(f"Could not read dataset CSV: {exc}") from exc

    missing = {TEXT_COLUMN, LABEL_COLUMN} - set(frame.columns)
    if missing:
        raise ValueError(
            "Dataset must contain columns 'text' and 'generated'. "
            f"Missing: {', '.join(sorted(missing))}"
        )

    frame = frame[[TEXT_COLUMN, LABEL_COLUMN]].copy()
    frame[TEXT_COLUMN] = frame[TEXT_COLUMN].fillna("").astype(str).str.strip()
    frame = frame[frame[TEXT_COLUMN].ne("")].copy()
    if frame.empty:
        raise ValueError("Dataset contains no non-empty text rows.")

    frame[LABEL_COLUMN] = frame[LABEL_COLUMN].map(normalize_label).astype("int8")
    counts = frame[LABEL_COLUMN].value_counts()
    if set(counts.index.tolist()) != {0, 1}:
        raise ValueError("Dataset must contain both classes: 0 (human) and 1 (AI-generated).")
    if counts.min() < 2:
        raise ValueError("Each class must contain at least two rows for a stratified split.")
    return frame.reset_index(drop=True)
