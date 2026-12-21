import pandas as pd
import pytest

from ai_text_detector.data import load_dataset, normalize_label


def test_normalize_label_values():
    assert normalize_label(0) == 0
    assert normalize_label(1.0) == 1
    assert normalize_label("human-written") == 0
    assert normalize_label("AI-generated") == 1


def test_unknown_label_is_rejected():
    with pytest.raises(ValueError):
        normalize_label("unknown")


def test_load_dataset_validates_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"body": ["text"], "label": [0]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="text.*generated"):
        load_dataset(path)


def test_load_dataset_filters_empty_text(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"text": ["hello", " ", "machine output", "human sample", "another human"], "generated": [0, 0, 1, 1, 0]}).to_csv(path, index=False)
    loaded = load_dataset(path)
    assert len(loaded) == 4
    assert set(loaded["generated"]) == {0, 1}


def test_load_dataset_rejects_single_class(tmp_path):
    path = tmp_path / "single_class.csv"
    pd.DataFrame({"text": ["one", "two", "three"], "generated": [0, 0, 0]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="both classes"):
        load_dataset(path)
