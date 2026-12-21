# Testing

Run the unit tests from the repository root:

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

The test suite checks text normalisation, CSV schema and labels, stratified model training, metric output, artifact loading, prediction probabilities, and local text-file reading. Tests use a small synthetic fixture only; it is not a benchmark and must not be used to claim real-world detector accuracy.
