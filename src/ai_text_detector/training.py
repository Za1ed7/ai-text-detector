"""Training, evaluation, and safe-path model artifact creation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from .data import LABEL_COLUMN, TEXT_COLUMN, load_dataset
from .model import build_pipeline

DEFAULT_TEST_SIZE = 0.30
DEFAULT_RANDOM_STATE = 42


def train_model(
    dataset_path: str | Path,
    model_path: str | Path,
    *,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, Any]:
    """Train an MNB pipeline and save model plus a JSON evaluation report."""
    if not 0.1 <= test_size <= 0.5:
        raise ValueError("test_size must be between 0.10 and 0.50.")

    data = load_dataset(dataset_path)
    x_train, x_test, y_train, y_test = train_test_split(
        data[TEXT_COLUMN],
        data[LABEL_COLUMN],
        test_size=test_size,
        random_state=random_state,
        stratify=data[LABEL_COLUMN],
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["human_written", "ai_generated"],
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1]).tolist()
    metrics: dict[str, Any] = {
        "model": "MultinomialNB",
        "features": "CountVectorizer + TfidfTransformer",
        "test_size": test_size,
        "random_state": random_state,
        "stratified_split": True,
        "dataset_rows_after_validation": int(len(data)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "class_counts": {
            "human_written": int((data[LABEL_COLUMN] == 0).sum()),
            "ai_generated": int((data[LABEL_COLUMN] == 1).sum()),
        },
        "accuracy": float(accuracy_score(y_test, predictions)),
        "classification_report": report,
        "confusion_matrix_labels": ["human_written", "ai_generated"],
        "confusion_matrix": matrix,
        "note": (
            "Evaluation is specific to the supplied dataset and split. "
            "It does not establish reliable AI-authorship detection in general."
        ),
    }

    destination = Path(model_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, destination)
    metrics_path = destination.with_suffix(destination.suffix + ".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
