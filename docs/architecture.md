# Architecture

```mermaid
flowchart TD
    A[AI_Human.csv] --> B[Dataset validation]
    B --> C[Stratified train/test split]
    C --> D[CountVectorizer]
    D --> E[TfidfTransformer]
    E --> F[Multinomial Naive Bayes]
    F --> G[Evaluation report]
    F --> H[Joblib model artifact]
    H --> I[CLI / Tkinter GUI]
    I --> J[Human-written or AI-generated model output]
```

## Design decisions

- A single scikit-learn `Pipeline` owns text cleaning, token counts, TF-IDF conversion, and classification. This keeps training and inference transformations consistent.
- `MultinomialNB(alpha=1.0)` is the primary classifier, matching the central implementation described in both supplied reports.
- The split is stratified and reproducible (`test_size=0.30`, `random_state=42` by default). This is a robustness improvement over the unstratified split shown in the source listing.
- The GUI and command-line interface load the same locally trained pipeline.
- Model artifacts and evaluation reports are generated locally and are excluded from Git by default.
