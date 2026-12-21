"""Model factory. Preprocessing lives inside the pipeline to prevent train/predict drift."""

from __future__ import annotations

from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from .preprocessing import clean_text


def build_pipeline() -> Pipeline:
    """Build the source project's CountVectorizer -> TF-IDF -> MNB pipeline."""
    return Pipeline(
        steps=[
            (
                "count_vectorizer",
                CountVectorizer(
                    preprocessor=clean_text,
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 1),
                    token_pattern=r"(?u)\b\w\w+\b",
                ),
            ),
            ("tfidf_transformer", TfidfTransformer(use_idf=True)),
            ("naive_bayes", MultinomialNB(alpha=1.0)),
        ]
    )
