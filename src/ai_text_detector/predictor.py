"""Prediction API for trained AI Text Detector artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib


@dataclass(frozen=True)
class Prediction:
    label: int
    label_name: str
    human_probability: float | None
    ai_probability: float | None
    warning: str = (
        "This is a probabilistic model output, not proof of authorship. "
        "Do not use it as the sole basis for academic, employment, or disciplinary decisions."
    )


class TextPredictor:
    def __init__(self, model_path: str | Path) -> None:
        path = Path(model_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(
                f"Model artifact not found: {path}. Train a model first using the train command."
            )
        # SECURITY: joblib uses pickle-based serialization. Only load artifacts
        # that you created yourself or obtained from a trusted source.
        try:
            self.pipeline = joblib.load(path)
        except Exception as exc:
            raise RuntimeError(f"Could not load model artifact: {exc}") from exc
        if not hasattr(self.pipeline, "predict"):
            raise TypeError("The model artifact does not expose a predict() method.")

    def predict(self, text: str) -> Prediction:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must be a non-empty string.")
        label = int(self.pipeline.predict([text])[0])
        if label not in (0, 1):
            raise ValueError(f"Unexpected model class: {label}")

        human_probability = ai_probability = None
        if hasattr(self.pipeline, "predict_proba"):
            probabilities = self.pipeline.predict_proba([text])[0]
            classes = list(self.pipeline.classes_)
            if 0 in classes:
                human_probability = float(probabilities[classes.index(0)])
            if 1 in classes:
                ai_probability = float(probabilities[classes.index(1)])

        return Prediction(
            label=label,
            label_name="AI-generated" if label == 1 else "Human-written",
            human_probability=human_probability,
            ai_probability=ai_probability,
        )
