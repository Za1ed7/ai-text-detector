# Security and responsible-use notes

- **Authorship is not provable by this model.** Do not treat a prediction as evidence of misconduct or as a definitive authorship determination.
- **False positives are possible.** A human-written text may be classified as AI-generated, and an AI-generated text may be classified as human-written.
- **Do not upload confidential text** to third-party services. The included pipeline runs locally after dependencies and the dataset have been installed.
- **Joblib artifacts are trusted-code inputs.** Joblib uses pickle-based serialization. Loading an untrusted `.joblib` or `.pkl` file can execute malicious code. Load only model files you created or obtained from a trusted source.
- **Dataset rights matter.** Review the original dataset's licence, privacy conditions, and provenance before using it or sharing it.
- The application does not transmit text to a remote API. The GUI reads local `.txt` files and optionally `.docx` files.
