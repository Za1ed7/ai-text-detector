from pathlib import Path
import pytest

from ai_text_detector.file_io import read_text_file


def test_reads_txt_file(tmp_path):
    p = tmp_path / "sample.txt"
    p.write_text("Hello detector", encoding="utf-8")
    assert read_text_file(p) == "Hello detector"


def test_rejects_unsupported_file(tmp_path):
    p = tmp_path / "sample.pdf"
    p.write_bytes(b"not a real pdf")
    with pytest.raises(ValueError, match="Supported input formats"):
        read_text_file(p)
