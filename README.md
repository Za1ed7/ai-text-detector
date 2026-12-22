# AI Text Detector

[![Tests](https://github.com/Za1ed7/ai-text-detector/actions/workflows/tests.yml/badge.svg)](https://github.com/Za1ed7/ai-text-detector/actions/workflows/tests.yml)
![CI Python](https://img.shields.io/badge/CI%20Python-3.12-blue?logo=python&logoColor=white)
[![License](https://img.shields.io/github/license/Za1ed7/ai-text-detector?label=license)](https://github.com/Za1ed7/ai-text-detector/blob/main/LICENSE)

**Author:** `Za1ed7`
**Project type:** Educational machine-learning prototype
**Language:** Python
**Primary model:** Multinomial Naive Bayes

AI Text Detector is an educational application that classifies a text sample as **human-written** or **AI-generated** using a classical NLP pipeline. It consolidates the common implementation described in two supplied project reports into one maintainable codebase.

> **Important:** This tool cannot prove authorship. Its output is probabilistic and may be wrong. It must not be used as the sole basis for academic, employment, or disciplinary decisions.

## Features

- Text classification with `CountVectorizer` → `TfidfTransformer` → `MultinomialNB`.
- Reproducible, stratified train/test split and evaluation metrics.
- Saved local model artifact using Joblib.
- Command-line training and prediction.
- English Tkinter desktop interface.
- Load `.txt` files; optional `.docx` support.
- Unit tests for preprocessing, data validation, training, prediction, and file reading.

## Evidence preview

The evidence folder includes two original demonstration screenshots from the supplied reports (the original UI text is Russian) and an English chart based on class proportions stated in those reports. These are historical examples, not screenshots of a newly reproduced model run.

![Original AI-generated example](docs/evidence/01-original-ai-generated-demo.png)

![Original human-written example](docs/evidence/02-original-human-written-demo.png)

![Source-reported class distribution](docs/evidence/03-reported-class-distribution.png)

## Project structure

```text
ai-text-detector/
├── data/                 # Add the original dataset locally; not redistributed
├── docs/                 # Architecture, source review, evaluation, security
├── models/               # Locally trained model artifacts (git-ignored)
├── scripts/              # Convenience entry points
├── src/ai_text_detector/ # Application package
└── tests/                # Automated tests
```

## Requirements

- Python 3.10 or later
- The dependencies in `requirements.txt`
- A local copy of `AI_Human.csv` for training

## Installation

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

For optional Word document loading, install the `docx` extra (already included in the `dev` extra):

```powershell
python -m pip install -e ".[docx]"
```

## Dataset

The source reports refer to `AI_Human.csv` with two columns:

- `text`: the text content;
- `generated`: `0` for human-written and `1` for AI-generated.

The CSV was not included in the supplied materials and is not included in this repository. Obtain it from its original source, check its licence and provenance, then pass the local file path to the training command. See [`data/README.md`](data/README.md).

## Train a model

```powershell
python -m ai_text_detector train --data "data\AI_Human.csv" --model "modelsi_text_detector.joblib"
```

The command writes the trained model and a companion `.metrics.json` file. The default split is 70% training and 30% testing, stratified by class, with `random_state=42`.

## Classify text

Command line:

```powershell
python -m ai_text_detector predict --model "modelsi_text_detector.joblib" --text "Paste a text sample here."
```

From a file:

```powershell
python -m ai_text_detector predict --model "modelsi_text_detector.joblib" --file "sample.txt"
```

## Launch the desktop app

```powershell
python -m ai_text_detector gui --model "modelsi_text_detector.joblib"
```

The interface allows text entry, opening a `.txt` or `.docx` file, running classification, and saving the result.

## Tests

```powershell
python -m pytest
```

Tests use small synthetic data fixtures to check software behaviour. They do not measure real-world AI-detection accuracy.

## Model and evaluation notes

The supplied reports state that their dataset contained 487,235 rows and report 95% accuracy for Multinomial Naive Bayes. The original CSV and saved model were not provided, so those results have not been independently reproduced here. The reports also contain a mismatch between the stated test-set size and the displayed confusion-matrix total. Full details are in [`docs/model-and-evaluation.md`](docs/model-and-evaluation.md) and [`docs/source-review.md`](docs/source-review.md).

## Security and responsible use

- Do not treat a score as proof of authorship.
- Do not use the detector as the sole basis for consequential decisions.
- Load only trusted Joblib model files; serialized model loading can execute code.
- Review the dataset's licence and privacy conditions before use.

See [`docs/security.md`](docs/security.md).
