# Source review and consolidation notes

Two supplied reports described the same AI-text classification project. Their main implementation and the extracted program-listing appendix are identical in the supplied files, so this repository consolidates them into one codebase instead of publishing two copies.

## Retained core

- Binary classification: human-written (`0`) versus AI-generated (`1`).
- Dataset schema: `text`, `generated`.
- Primary pipeline: `CountVectorizer` → `TfidfTransformer` → `MultinomialNB`.
- `joblib` model persistence.
- Desktop interface for text entry, file loading, classification, and saving results.

## Corrections made

- Replaced the hard-coded Google Colab path with an explicit dataset argument.
- Removed unused imports and notebook-only inspection commands from the training script.
- Put text cleaning inside the model pipeline so training and inference use the same transformations. The original appendix applied different cleaning steps in the training and prediction paths.
- Removed mandatory NLTK downloads at runtime; the repository uses deterministic preprocessing and scikit-learn's built-in English stop-word list.
- Added schema validation, empty-text handling, class checks, stratified splitting, consistent metrics, and tests.
- Rebuilt the GUI in English and separated it from model training.

## Claims that were not copied as verified facts

- The source-reported 95% accuracy and the Logistic Regression comparison were not reproducible because the original `AI_Human.csv` and trained model artifact were not attached.
- The source's reported test-set size (146,171) conflicts with the total number of entries displayed in its confusion matrix (175,871). The matrix is not treated as verified evidence.
- The report's screenshots are retained only as historical interface examples. They show the original Russian-language UI, not the English GUI implemented here.

No original student's name, supervisor's name, university logo, or personal attribution is used as project metadata. The repository author field is `Za1ed7`.
