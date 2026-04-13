"""Run ASR models against benchmark test cases and save predictions.

Loads test_cases.jsonl, resolves audio files from each case's audio field,
runs inference with each configured model, and outputs per-model JSONL
prediction files to results/.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# Default benchmark target models
# Example: "my-model": "path/to/model" or "user/model-name" (HuggingFace)
DEFAULT_MODELS = {
    "qwen3-asr-base": "mlx-community/Qwen3-ASR-1.7B-8bit",
}

# Path configuration
RESULTS_DIR = Path.cwd() / "results"


def load_jsonl(path: Path) -> list[dict]:
    """Load a JSONL file as a list of dicts."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def match_test_cases(cases: list[dict], dataset_dir: Path = Path(".")) -> list[tuple[dict, str]]:
    """Resolve audio files from the audio field of test cases.

    Args:
        cases: List of test cases.
        dataset_dir: Directory containing test_cases.jsonl. Used for resolving audio paths.

    Returns:
        List of matched (test_case, audio_path) tuples.
        Prints warnings for unmatched cases.
    """
    matched: list[tuple[dict, str]] = []
    unmatched = 0
    for case in cases:
        audio_path = str(dataset_dir / case["audio"])
        if os.path.isfile(audio_path):
            matched.append((case, audio_path))
        else:
            unmatched += 1
            if unmatched <= 5:
                print(
                    f"  Warning: audio not found for {case['id']}: "
                    f"{audio_path}"
                )
    if unmatched > 5:
        print(f"  ... {unmatched - 5} more unmatched")
    print(f"  Matched: {len(matched)}/{len(cases)} test cases")
    if unmatched > 0:
        print(f"  Unmatched: {unmatched}")
    return matched


def run_model(
    model_name: str,
    model_path: str,
    matched_cases: list[tuple[dict, str]],
    output_path: Path,
) -> None:
    """Run inference on all matched test cases with a single ASR model.

    Loads the model, runs inference on each audio file, and saves
    predictions in JSONL format (id + text fields).
    """
    from mlx_audio.stt import load

    print(f"\n{'=' * 60}")
    print(f"Model: {model_name} ({model_path})")
    print(f"{'=' * 60}")

    print("Loading model...")
    t0 = time.time()
    model = load(model_path)
    load_time = time.time() - t0
    print(f"Model loaded: {load_time:.1f}s")

    predictions: list[dict] = []
    total = len(matched_cases)
    t_start = time.time()

    for i, (case, audio_path) in enumerate(matched_cases):
        case_id = case["id"]

        try:
            result = model.generate(audio_path, language="Japanese")
            text = result.text if hasattr(result, "text") else str(result)
        except Exception as e:
            print(f"  Error ({case_id}): {e}")
            text = ""

        predictions.append({"id": case_id, "text": text})

        # Progress log every 50 cases
        if (i + 1) % 50 == 0 or (i + 1) == total:
            elapsed = time.time() - t_start
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            eta = (total - i - 1) / rate if rate > 0 else 0
            print(
                f"  [{i + 1}/{total}] "
                f"{elapsed:.0f}s elapsed, "
                f"{rate:.1f} cases/s, "
                f"ETA {eta:.0f}s"
            )

    # Save predictions
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for pred in predictions:
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")

    total_time = time.time() - t_start
    if total > 0:
        print(f"\nDone: {total} cases / {total_time:.1f}s ({total_time / total:.2f}s/case)")
    else:
        print(f"\nDone: 0 cases")
    print(f"Predictions saved to: {output_path}")

    # Release model memory
    del model


def _parse_model_pair(s: str) -> tuple[str, str]:
    """Parse a string in 'name=path' format."""
    if "=" not in s:
        raise ValueError(f"Model spec must be in 'name=path' format: {s}")
    name, path = s.split("=", 1)
    return name.strip(), path.strip()


def main() -> None:
    """CLI entry point: run ASR model inference."""
    import argparse

    parser = argparse.ArgumentParser(
        description="ADLIB: ASR Model Inference Runner"
    )
    parser.add_argument(
        "--models",
        nargs="*",
        metavar="NAME=PATH",
        help=(
            "Specify models in name=path format "
            "(e.g., qwen3-asr-base=mlx-community/Qwen3-ASR-1.7B-8bit)"
        ),
    )
    parser.add_argument(
        "--test-cases",
        required=True,
        help="Path to test cases JSONL file (e.g., domains/devterm/dataset/test_cases.jsonl)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(RESULTS_DIR),
        help=f"Output directory for results (default: {RESULTS_DIR})",
    )
    args = parser.parse_args()

    # Determine model configuration
    if args.models:
        models_to_run = {}
        for spec in args.models:
            name, path = _parse_model_pair(spec)
            models_to_run[name] = path
    else:
        models_to_run = dict(DEFAULT_MODELS)

    results_dir = Path(args.output_dir)
    test_cases_path = Path(args.test_cases)

    print("ADLIB: Model Inference Runner")
    print("=" * 60)

    # Load and validate test cases
    print("\nLoading test cases...")
    cases = load_jsonl(test_cases_path)
    print(f"  Loaded {len(cases)} test cases")

    from adlib.validate import validate_test_cases
    validation_errors = validate_test_cases(cases)
    if validation_errors:
        print(f"\nError: {len(validation_errors)} validation error(s):")
        for err in validation_errors[:10]:
            print(f"  - {err}")
        if len(validation_errors) > 10:
            print(f"  ... and {len(validation_errors) - 10} more")
        sys.exit(1)

    # Match test cases with audio files
    print("\nMatching test cases with audio files...")
    dataset_dir = test_cases_path.parent
    matched = match_test_cases(cases, dataset_dir)

    if len(matched) != len(cases):
        print(f"Error: only {len(matched)}/{len(cases)} test cases matched audio files.")
        print("Ensure all audio files are downloaded. Aborting.")
        sys.exit(1)

    # Run each model
    for model_name, model_path in models_to_run.items():
        output_path = results_dir / f"predictions_{model_name}.jsonl"
        run_model(model_name, model_path, matched, output_path)

    print(f"\n{'=' * 60}")
    print("All model inference complete.")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
