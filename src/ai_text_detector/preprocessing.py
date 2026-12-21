"""Text normalisation shared by training and inference."""

from __future__ import annotations

import html
import re
from typing import Any

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCTUATION_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)


def clean_text(value: Any) -> str:
    """Return a conservative, consistent text representation.

    This is deliberately deterministic and has no external NLTK downloads.
    HTML tags are removed, entities are decoded, punctuation is replaced with
    spaces (rather than concatenating adjacent words), and whitespace is
    normalised. Lowercasing and stop-word filtering are handled by the
    CountVectorizer in the trained pipeline.
    """
    if value is None:
        return ""
    text = str(value)
    text = html.unescape(text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _PUNCTUATION_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()
