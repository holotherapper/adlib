"""Term Accuracy module — determines the presence of technical terms in ASR output.

Provides the following:
- find_term(): Check term presence with boundary conditions
- compute_term_accuracy(): Compute Term Accuracy metrics for a single test case
"""

from __future__ import annotations

import unicodedata

from adlib.normalize import _check_boundary


def find_term(
    text: str,
    term: str,
    term_type: str,
    alternatives: list[str] | None = None,
) -> bool:
    """Check whether a term exists in *text* with boundary conditions.

    Inputs are NFC-normalized internally for consistent results.

    Args:
        text: ASR output text to search in.
        term: Primary term to search for.
        term_type: ``"exact"`` or ``"flexible"``.
        alternatives: Additional surface forms (flexible only).

    Returns:
        True if the term is found at a valid boundary position.
        For flexible terms, also returns True if any alternative matches.
    """
    from adlib.normalize import normalize_text
    text = normalize_text(text)
    term = unicodedata.normalize("NFC", term)

    if _find_with_boundary(text, term):
        return True

    if term_type == "flexible" and alternatives:
        for alt in alternatives:
            if _find_with_boundary(text, unicodedata.normalize("NFC", alt)):
                return True

    return False


def _find_with_boundary(text: str, term: str) -> bool:
    """Check whether *term* appears in *text* at a valid boundary position."""
    return _find_span(text, term) is not None


def _find_span(
    text: str, term: str, used: list[tuple[int, int]] | None = None
) -> tuple[int, int] | None:
    """Find the first boundary-valid occurrence of *term* in *text*.

    If *used* is given, skip spans overlapping any used region.
    Returns (start, end) or None.
    """
    start = 0
    while True:
        idx = text.find(term, start)
        if idx == -1:
            return None
        end = idx + len(term)
        if _check_boundary(text, idx, end):
            if used is not None:
                if any(idx < ue and end > us for us, ue in used):
                    start = idx + 1
                    continue
            return (idx, end)
        start = idx + 1


def compute_term_accuracy(output: str, terms: list[dict]) -> dict:
    """Compute Term Accuracy for a single test case.

    Args:
        output: ASR model output text (will be NFC-normalized internally).
        terms: List of term dicts. Each dict has ``text``, ``type``,
            and optionally ``alternatives`` keys.

    Returns:
        Dict containing ``term_accuracy``, ``exact_term_accuracy``,
        ``flexible_term_accuracy``, and ``details``.
    """
    from adlib.normalize import normalize_text
    output = normalize_text(output)
    details: list[dict] = []
    exact_total = 0
    exact_correct = 0
    flexible_total = 0
    flexible_correct = 0

    for term in terms:
        text = unicodedata.normalize("NFC", term["text"])
        term_type = term["type"]
        alternatives = [unicodedata.normalize("NFC", a) for a in term.get("alternatives", [])] or None

        detail: dict = {"text": text, "type": term_type, "matched": False}

        # Check primary text first
        if _find_with_boundary(output, text):
            detail["matched"] = True
        elif term_type == "flexible" and alternatives:
            for alt in alternatives:
                if _find_with_boundary(output, alt):
                    detail["matched"] = True
                    detail["matched_variant"] = alt
                    break

        # Accumulate counts
        if term_type == "exact":
            exact_total += 1
            if detail["matched"]:
                exact_correct += 1
        else:
            flexible_total += 1
            if detail["matched"]:
                flexible_correct += 1

        details.append(detail)

    total = exact_total + flexible_total
    correct = exact_correct + flexible_correct

    return {
        "term_accuracy": correct / total if total > 0 else 1.0,
        "exact_term_accuracy": exact_correct / exact_total if exact_total > 0 else 1.0,
        "flexible_term_accuracy": (
            flexible_correct / flexible_total if flexible_total > 0 else 1.0
        ),
        "details": details,
    }
