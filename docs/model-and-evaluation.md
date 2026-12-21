# Model and evaluation

## Primary model

The implementation follows the core model documented in the supplied reports:

1. `CountVectorizer` extracts unigram word-count features.
2. `TfidfTransformer(use_idf=True)` weights the features.
3. `MultinomialNB(alpha=1.0)` predicts the binary label.

Labels are defined as `0 = human-written` and `1 = AI-generated`.

## Training procedure

The default training configuration uses a 70/30 stratified split with `random_state=42`. The training command saves:

- a locally generated `joblib` pipeline;
- a JSON metrics file containing accuracy, precision, recall, F1-score, class counts, and the confusion matrix.

The pipeline is fitted only on the training partition. Test data is held out for evaluation.

## Source-reported results (not reproduced)

The supplied reports state that the dataset contained 487,235 rows and reported 95% accuracy for Multinomial Naive Bayes. They also describe an experimental Logistic Regression comparison at 96%. These values are preserved as historical claims from the reports, **not as verified results of this repository**. The original CSV and saved model were not provided, so this repository cannot independently reproduce those scores.

The source reports also contain a numerical inconsistency: the stated 30% test split contains 146,171 records, while the displayed confusion-matrix cells sum to 175,871. The confusion matrix is therefore not republished as a validated result.

## Important interpretation limit

A text classifier learns statistical patterns from its training set. It cannot reliably establish who authored a particular text. Human editing, paraphrasing, domain changes, language differences, and newer generation models can change performance. Treat output as a weak signal for review, never as proof or as the sole basis for academic, employment, or disciplinary action.
