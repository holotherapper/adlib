# ADLIB — DevTerm Domain

ASR evaluation domain for software development terminology.

## Dataset

- `dataset/test_cases.jsonl` — 247 test cases (reference text + term annotations)
- Audio files hosted on HuggingFace: https://huggingface.co/datasets/holotherapper/adlib-devterm

## Configuration

Reference files documenting the domain's term and speaker definitions. These are not loaded at runtime — all evaluation data is embedded in `test_cases.jsonl`.

- `config/flexible_terms.json` — Flexible/exact term definitions
- `config/categories.json` — Category-based term classification
- `config/speakers.json` — Speaker metadata (3 speakers, anonymized)

## Evaluation

```bash
adlib predictions.jsonl --test-cases domains/devterm/dataset/test_cases.jsonl --model-name "your-model"
```
