from __future__ import annotations

import pandas as pd
import pytest

from ai_text_detector.predictor import TextPredictor
from ai_text_detector.training import train_model


def test_training_saves_model_and_metrics(tmp_path, small_training_frame):
    data_path = tmp_path / "train.csv"
    model_path = tmp_path / "model.joblib"
    small_training_frame.to_csv(data_path, index=False)

    metrics = train_model(data_path, model_path, test_size=0.30, random_state=7)

    assert model_path.is_file()
    assert model_path.with_suffix(".joblib.metrics.json").is_file()
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["test_rows"] > 0
    assert metrics["stratified_split"] is True


def test_predictor_rejects_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        TextPredictor(tmp_path / "missing.joblib")


def test_predictor_returns_probability_scores(tmp_path, small_training_frame):
    data_path = tmp_path / "train.csv"
    model_path = tmp_path / "model.joblib"
    small_training_frame.to_csv(data_path, index=False)
    train_model(data_path, model_path, test_size=0.30, random_state=7)

    result = TextPredictor(model_path).predict("In conclusion, this overview discusses effective communication.")
    assert result.label in (0, 1)
    assert result.label_name in {"Human-written", "AI-generated"}
    assert result.human_probability is not None
    assert result.ai_probability is not None
    assert abs(result.human_probability + result.ai_probability - 1.0) < 1e-8


def test_predictor_rejects_empty_text(tmp_path, small_training_frame):
    data_path = tmp_path / "train.csv"
    model_path = tmp_path / "model.joblib"
    small_training_frame.to_csv(data_path, index=False)
    train_model(data_path, model_path, test_size=0.30, random_state=7)
    with pytest.raises(ValueError, match="non-empty"):
        TextPredictor(model_path).predict("   ")


def test_training_rejects_invalid_test_size(tmp_path, small_training_frame):
    data_path = tmp_path / "train.csv"
    small_training_frame.to_csv(data_path, index=False)
    with pytest.raises(ValueError, match="test_size"):
        train_model(data_path, tmp_path / "model.joblib", test_size=0.8)
