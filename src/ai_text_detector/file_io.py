"""Text-file readers used by the desktop application."""

from __future__ import annotations

from pathlib import Path


def read_text_file(path: str | Path) -> str:
    """Read a .txt or .docx file. DOCX support is an optional dependency."""
    file_path = Path(path).expanduser()
    suffix = file_path.suffix.lower()
    if suffix == ".txt":
        return file_path.read_text(encoding="utf-8-sig")
    if suffix == ".docx":
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError(
                "DOCX support is optional. Install it with: pip install '.[docx]'"
            ) from exc
        document = Document(file_path)
        return "\n".join(paragraph.text for paragraph in document.paragraphs).strip()
    raise ValueError("Supported input formats are .txt and .docx.")
