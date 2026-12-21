# Dataset setup

The source reports describe a file named `AI_Human.csv` with two columns:

| Column | Meaning |
|---|---|
| `text` | Text content to classify |
| `generated` | `0` for human-written, `1` for AI-generated |

The original CSV was **not included** with the supplied reports, so it is not redistributed in this repository. Obtain the dataset from its original source, review its licence and provenance, and place a local copy at `data/AI_Human.csv` (or pass another path to the training command).

Do not commit private, copyrighted, or otherwise restricted datasets to a public repository.
