"""Main evaluation script — CER + Term Accuracy + Composite Score.

Provides the following:
- compute_cer_for_case(): Compute CER for a single test case
- evaluate_all(): Comprehensive evaluation including micro-averaged metrics,
  per-category breakdown, Bootstrap CI, and Composite Score
- _bootstrap_ci_ratio(): Bootstrap confidence interval helper (ratio-based)
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import jiwer
import numpy as np

from adlib import __version__
from adlib.normalize import normalize_text, replace_flexible_terms
from adlib.term_match import compute_term_accuracy


def compute_cer_for_case(output: str, case: dict) -> dict:
    """Compute CER for a single test case.

    Processing steps:
    1. Normalize both reference and output with ``normalize_text()``
    2. Replace flexible terms in normalized output with ``replace_flexible_terms()``
       — prevents CER penalty from flexible alternatives
    3. Compute CER with ``jiwer.cer()``
    4. Clamp: ``min(cer, 1.0)``

    Edge cases:
    - Empty reference + empty output → 0.0
    - Empty reference + non-empty output → 1.0

    Args:
        output: ASR model output text.
        case: Test case dict with ``reference`` and ``terms`` keys.

    Returns:
        Dict containing ``cer``, ``reference_normalized``, ``output_normalized``.
    """
    output = output or ""
    reference = case["reference"]
    terms = case.get("terms", [])

    # Step 1: Normalize
    ref_norm = normalize_text(reference)
    out_norm = normalize_text(output)

    # Step 2: Replace flexible terms in normalized output
    out_norm = replace_flexible_terms(out_norm, terms)

    # Edge cases
    if not ref_norm and not out_norm:
        return {
            "cer": 0.0,
            "reference_normalized": ref_norm,
            "output_normalized": out_norm,
        }
    if not ref_norm:
        return {
            "cer": 1.0,
            "reference_normalized": ref_norm,
            "output_normalized": out_norm,
        }

    # Step 3: Compute CER
    cer = jiwer.cer(ref_norm, out_norm)

    # Step 4: Clamp
    cer = min(cer, 1.0)

    return {
        "cer": cer,
        "reference_normalized": ref_norm,
        "output_normalized": out_norm,
    }


def _bootstrap_ci_ratio(
    pairs: list[tuple[int, int]],
    n_bootstrap: int = 10000,
    ci: float = 0.95,
) -> tuple[float, float]:
    """Compute ratio-based Bootstrap confidence interval.

    To align with micro-averaging, resamples (numerator, denominator) pairs
    and computes sum(numerator) / sum(denominator) for each bootstrap sample.

    Args:
        pairs: List of (numerator, denominator) tuples.
            For CER: (edit_distance, ref_length)
            For Term Accuracy: (correct_count, total_count)
        n_bootstrap: Number of bootstrap iterations.
        ci: Confidence level (e.g., 0.95 for 95% CI).

    Returns:
        Tuple of (lower_bound, upper_bound).
    """
    if not pairs:
        return (0.0, 0.0)

    rng = np.random.default_rng(seed=42)
    arr = np.array(pairs)  # shape: (n, 2)
    n = len(arr)

    boot_stats = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        indices = rng.integers(0, n, size=n)
        sample = arr[indices]
        denom = sample[:, 1].sum()
        if denom == 0:
            boot_stats[i] = np.nan
        else:
            boot_stats[i] = min(sample[:, 0].sum() / denom, 1.0)

    # Exclude zero-denominator samples from CI computation
    valid = boot_stats[~np.isnan(boot_stats)]
    if len(valid) == 0:
        return (0.0, 0.0)

    alpha = (1 - ci) / 2
    lower = float(np.percentile(valid, alpha * 100))
    upper = float(np.percentile(valid, (1 - alpha) * 100))

    return (lower, upper)


def evaluate_all(
    cases: list[dict],
    outputs: dict[str, str],
    model_name: str = "unknown",
    cer_weight: float = 0.4,
    term_weight: float = 0.6,
) -> dict:
    """Evaluate all test cases.

    Computes:
    - Per-case CER and Term Accuracy
    - Micro-averaged CER: sum(edit_distances) / sum(reference_lengths)
    - Overall Term Accuracy: sum(correct_terms) / sum(total_terms)
    - Separate Exact/Flexible Term Accuracy tallies
    - Composite Score: cer_weight * (1 - CER) + term_weight * Term Accuracy
    - Per-category breakdown
    - Bootstrap CI (95%, B=10000, seed=42) for CER and Term Accuracy
      using ratio-based resampling consistent with micro-averaging

    Args:
        cases: List of test case dicts.
        outputs: Mapping of case ID → ASR model output text.
        model_name: Name of the model being evaluated.
        cer_weight: Weight for (1 - CER) in the Composite Score.
        term_weight: Weight for Term Accuracy in the Composite Score.

    Returns:
        Result dict containing overall, by_category, and per_case sections.
    """
    per_case: list[dict] = []

    if abs((cer_weight + term_weight) - 1.0) > 1e-6:
        raise ValueError(
            f"cer_weight ({cer_weight}) + term_weight ({term_weight}) must equal 1.0"
        )

    # Accumulators for micro-averaging
    total_edit_distance = 0
    total_ref_length = 0
    total_correct_terms = 0
    total_terms_count = 0
    total_exact_correct = 0
    total_exact_count = 0
    total_flexible_correct = 0
    total_flexible_count = 0

    # Pair lists for Bootstrap CI
    cer_pairs: list[tuple[int, int]] = []  # (edit_distance, ref_length)
    term_pairs: list[tuple[int, int]] = []  # (correct_count, total_count)

    # Per-category accumulators
    by_category: dict[str, dict[str, Any]] = {}

    for case in cases:
        case_id = case["id"]
        output_text = outputs.get(case_id, "")
        terms = case.get("terms", [])

        # Compute CER
        cer_result = compute_cer_for_case(output_text, case)
        case_cer = cer_result["cer"]

        # Compute Term Accuracy on normalized output (before flexible replacement)
        out_norm_for_terms = normalize_text(output_text or "")
        term_result = compute_term_accuracy(out_norm_for_terms, terms)

        # Accumulate for micro-averaged CER (cache process_characters result)
        ref_norm = cer_result["reference_normalized"]
        out_norm = cer_result["output_normalized"]
        case_edit_dist = 0
        case_ref_len = 0
        if ref_norm:
            chars_result = jiwer.process_characters(ref_norm, out_norm)
            case_edit_dist = (
                chars_result.substitutions
                + chars_result.insertions
                + chars_result.deletions
            )
            case_ref_len = len(ref_norm)
        elif out_norm:
            # Empty reference but non-empty output: use output length as both
            # edit distance and ref length to produce CER=1.0 in aggregate
            case_edit_dist = len(out_norm)
            case_ref_len = len(out_norm)
        total_edit_distance += case_edit_dist
        total_ref_length += case_ref_len

        # Collect pairs for Bootstrap CI
        cer_pairs.append((case_edit_dist, case_ref_len))

        # Accumulate term counts
        case_correct = 0
        case_total = 0
        for detail in term_result["details"]:
            case_total += 1
            total_terms_count += 1
            if detail["matched"]:
                case_correct += 1
                total_correct_terms += 1
            if detail["type"] == "exact":
                total_exact_count += 1
                if detail["matched"]:
                    total_exact_correct += 1
            else:
                total_flexible_count += 1
                if detail["matched"]:
                    total_flexible_correct += 1

        term_pairs.append((case_correct, case_total))

        # Per-category aggregation (reuse cached edit_distance)
        category = case.get("category", "uncategorized")
        if category not in by_category:
            by_category[category] = {
                "edit_distance": 0,
                "ref_length": 0,
                "correct_terms": 0,
                "total_terms": 0,
            }
        cat = by_category[category]
        cat["edit_distance"] += case_edit_dist
        cat["ref_length"] += case_ref_len
        for detail in term_result["details"]:
            cat["total_terms"] += 1
            if detail["matched"]:
                cat["correct_terms"] += 1

        # Per-case result
        per_case.append(
            {
                "id": case_id,
                "cer": case_cer,
                "term_results": term_result["details"],
            }
        )

    # Micro-averaged CER
    micro_cer = (
        total_edit_distance / total_ref_length if total_ref_length > 0 else 0.0
    )
    micro_cer = min(micro_cer, 1.0)

    # Overall Term Accuracy
    overall_term_acc = (
        total_correct_terms / total_terms_count if total_terms_count > 0 else 1.0
    )
    exact_term_acc = (
        total_exact_correct / total_exact_count if total_exact_count > 0 else 1.0
    )
    flexible_term_acc = (
        total_flexible_correct / total_flexible_count
        if total_flexible_count > 0
        else 1.0
    )

    # Composite Score
    composite_score = cer_weight * (1 - micro_cer) + term_weight * overall_term_acc

    # Bootstrap CI (ratio-based, consistent with micro-averaging)
    cer_ci = _bootstrap_ci_ratio(cer_pairs)
    if total_terms_count == 0:
        # No terms to evaluate — CI matches the vacuous point estimate
        term_acc_ci = (1.0, 1.0)
    else:
        term_acc_ci = _bootstrap_ci_ratio(term_pairs)

    # Per-category summary
    by_category_summary: dict[str, dict[str, float]] = {}
    for cat_name, cat_data in by_category.items():
        cat_cer = min(
            cat_data["edit_distance"] / cat_data["ref_length"]
            if cat_data["ref_length"] > 0
            else 0.0,
            1.0,
        )
        cat_term_acc = (
            cat_data["correct_terms"] / cat_data["total_terms"]
            if cat_data["total_terms"] > 0
            else 1.0
        )
        by_category_summary[cat_name] = {
            "cer": cat_cer,
            "term_accuracy": cat_term_acc,
        }

    return {
        "version": __version__,
        "model": model_name,
        "date": date.today().isoformat(),
        "overall": {
            "cer": micro_cer,
            "cer_ci_95": list(cer_ci),
            "term_accuracy": overall_term_acc,
            "term_accuracy_ci_95": list(term_acc_ci),
            "exact_term_accuracy": exact_term_acc,
            "flexible_term_accuracy": flexible_term_acc,
            "composite_score": composite_score,
            "num_test_cases": len(cases),
            "num_terms": total_terms_count,
        },
        "by_category": by_category_summary,
        "per_case": per_case,
    }


def main() -> None:
    """CLI entry point: evaluate prediction file and output results."""
    import argparse
    import os
    import sys

    parser = argparse.ArgumentParser(description="ADLIB Evaluation Tool")
    parser.add_argument(
        "predictions", help="Predictions JSONL file (id + text fields)"
    )
    parser.add_argument("--test-cases", required=True, help="Path to test cases JSONL file")
    parser.add_argument("--model-name", default="unknown")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    with open(args.test_cases, encoding="utf-8") as f:
        cases = []
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Error: malformed JSON at line {i} in {args.test_cases}: {e}")
                sys.exit(1)
            if not isinstance(row, dict):
                print(f"Error: line {i} in {args.test_cases} is not a JSON object.")
                sys.exit(1)
            cases.append(row)
    with open(args.predictions, encoding="utf-8") as f:
        preds = []
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                p = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Error: malformed JSON at line {i} in {args.predictions}: {e}")
                sys.exit(1)
            if not isinstance(p, dict):
                print(f"Error: line {i} in {args.predictions} is not a JSON object.")
                sys.exit(1)
            if "id" not in p or "text" not in p:
                print(f"Error: line {i} in {args.predictions} is missing 'id' or 'text' field.")
                sys.exit(1)
            if not isinstance(p["id"], str):
                print(f"Error: line {i} in {args.predictions} has non-string 'id'.")
                sys.exit(1)
            if not isinstance(p["text"], str):
                print(f"Error: line {i} in {args.predictions} has non-string 'text'.")
                sys.exit(1)
            preds.append(p)
    outputs: dict[str, str] = {}
    for p in preds:
        pid = p["id"]
        if pid in outputs:
            print(f"Warning: duplicate prediction id '{pid}'. Using last occurrence.")
        outputs[pid] = p["text"]

    case_ids: set[str] = set()
    for c in cases:
        cid = c.get("id")
        if not isinstance(cid, str):
            print(f"Error: test case missing or invalid 'id' field. Run validation first.")
            sys.exit(1)
        case_ids.add(cid)
    missing = case_ids - set(outputs.keys())
    if missing:
        print(f"Warning: {len(missing)}/{len(cases)} test cases have no corresponding predictions (evaluated as empty strings)")

    from adlib.validate import validate_test_cases
    validation_errors = validate_test_cases(cases)
    if validation_errors:
        print(f"Error: {len(validation_errors)} validation error(s) in test cases:")
        for err in validation_errors[:10]:
            print(f"  - {err}")
        if len(validation_errors) > 10:
            print(f"  ... and {len(validation_errors) - 10} more")
        sys.exit(1)

    results = evaluate_all(cases, outputs, model_name=args.model_name)

    o = results["overall"]
    print(f"\n{'=' * 50}")
    print(f"Model: {results['model']}")
    print(f"{'=' * 50}")
    print(
        f"CER:              {o['cer']:.1%}"
        f" (95% CI: {o['cer_ci_95'][0]:.1%} - {o['cer_ci_95'][1]:.1%})"
    )
    print(
        f"Term Accuracy:    {o['term_accuracy']:.1%}"
        f" (95% CI: {o['term_accuracy_ci_95'][0]:.1%}"
        f" - {o['term_accuracy_ci_95'][1]:.1%})"
    )
    print(f"  Exact:          {o['exact_term_accuracy']:.1%}")
    print(f"  Flexible:       {o['flexible_term_accuracy']:.1%}")
    print(f"Composite Score:  {o['composite_score']:.4f}")
    print(f"Test Cases:       {o['num_test_cases']}")
    print(f"Terms Evaluated:  {o['num_terms']}")

    if results["by_category"]:
        print(f"\n{'Category':<15} {'CER':>8} {'Term Acc':>10}")
        print("-" * 35)
        for cat, data in sorted(results["by_category"].items()):
            print(f"{cat:<15} {data['cer']:>7.1%} {data['term_accuracy']:>9.1%}")

    out_path = args.output or f"results/{results['model']}_{results['date']}.json"
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
