"""Test case JSONL validator for the ADLIB project.

Validates structural correctness of test cases before evaluation:
required fields, unique IDs, valid categories, term consistency, etc.
"""

import unicodedata

from adlib.normalize import _check_boundary

REQUIRED_FIELDS = {"id", "audio", "reference", "terms", "category", "speaker_id"}
VALID_TERM_TYPES = {"exact", "flexible"}


def validate_test_cases(cases: list[dict]) -> list[str]:
    """Validate a list of test case dicts and return error messages.

    Args:
        cases: List of test case dicts to validate.

    Returns:
        List of error message strings. An empty list means all cases are valid.
    """
    errors: list[str] = []

    # Check for duplicate IDs (skip non-dict rows; those are caught below)
    seen_ids: dict[str, int] = {}
    for idx, case in enumerate(cases):
        if not isinstance(case, dict):
            errors.append(f"Case index {idx}: row must be a JSON object, got {type(case).__name__}")
            continue
        case_id = case.get("id")
        if case_id is not None and isinstance(case_id, str):
            if case_id in seen_ids:
                errors.append(
                    f"Case index {idx}: duplicate id '{case_id}' "
                    f"(first seen at index {seen_ids[case_id]})"
                )
            else:
                seen_ids[case_id] = idx

    # Per-case validation (skip non-dict rows already reported above)
    for idx, case in enumerate(cases):
        if not isinstance(case, dict):
            continue
        case_id = case.get("id", f"<index {idx}>")
        _validate_case(case, idx, case_id, errors)

    return errors


def _validate_case(
    case: dict, idx: int, case_id: str, errors: list[str]
) -> None:
    """Validate a single test case and append any errors found to the list."""
    # Check required fields and string types
    STRING_FIELDS = {"id", "audio", "reference", "category", "speaker_id"}
    for field in REQUIRED_FIELDS:
        if field not in case:
            errors.append(
                f"Case '{case_id}' (index {idx}): missing required field '{field}'"
            )
        elif field in STRING_FIELDS and not isinstance(case[field], str):
            errors.append(
                f"Case '{case_id}' (index {idx}): '{field}' must be a string, "
                f"got {type(case[field]).__name__}"
            )
        elif field in STRING_FIELDS and isinstance(case[field], str) and not case[field]:
            errors.append(
                f"Case '{case_id}' (index {idx}): '{field}' must not be empty"
            )

    # Validate category (must be a non-empty string)
    category = case.get("category")
    if category is not None and (not isinstance(category, str) or not category):
        errors.append(
            f"Case '{case_id}' (index {idx}): category must be a non-empty string"
        )

    # Validate terms (skip boundary check if reference is not a valid string)
    terms = case.get("terms")
    reference = case.get("reference")
    if not isinstance(reference, str):
        reference = ""
    if terms is not None:
        if not isinstance(terms, list):
            errors.append(
                f"Case '{case_id}' (index {idx}): 'terms' must be a list, "
                f"got {type(terms).__name__}"
            )
        else:
            for term_idx, term in enumerate(terms):
                if not isinstance(term, dict):
                    errors.append(
                        f"Case '{case_id}' (index {idx}), term {term_idx}: "
                        f"term entry must be a dict, got {type(term).__name__}"
                    )
                    continue
                _validate_term(term, term_idx, case_id, idx, reference, errors)


def _validate_term(
    term: dict,
    term_idx: int,
    case_id: str,
    case_idx: int,
    reference: str,
    errors: list[str],
) -> None:
    """Validate a single term entry within a test case."""
    prefix = f"Case '{case_id}' (index {case_idx}), term {term_idx}"

    # Check required term fields
    has_text = "text" in term
    has_type = "type" in term

    if not has_text:
        errors.append(f"{prefix}: missing required field 'text'")
    if not has_type:
        errors.append(f"{prefix}: missing required field 'type'")

    # Validate term type
    term_type = term.get("type")
    if has_type and term_type not in VALID_TERM_TYPES:
        errors.append(
            f"{prefix}: invalid term type '{term_type}'. "
            f"Must be one of: {', '.join(sorted(VALID_TERM_TYPES))}"
        )

    # Check that term text is a non-empty string and found in reference with boundary rules
    term_text = term.get("text")
    if has_text:
        if not isinstance(term_text, str):
            errors.append(f"{prefix}: term text must be a string")
        elif not term_text:
            errors.append(f"{prefix}: term text must not be empty")
        else:
            # Apply same normalization as scoring (NFC + newline removal)
            from adlib.normalize import normalize_text
            ref_nfc = normalize_text(reference)
            text_nfc = unicodedata.normalize("NFC", term_text)
            # Use boundary-aware search consistent with scoring
            found = False
            start = 0
            while True:
                idx_match = ref_nfc.find(text_nfc, start)
                if idx_match == -1:
                    break
                if _check_boundary(ref_nfc, idx_match, idx_match + len(text_nfc)):
                    found = True
                    break
                start = idx_match + 1
            if not found:
                errors.append(
                    f"{prefix}: term text '{term_text}' not found in reference "
                    f"at a valid boundary position"
                )

    # Flexible terms must have a non-empty list of non-empty strings as alternatives
    if term_type == "flexible":
        alternatives = term.get("alternatives")
        if not isinstance(alternatives, list) or not alternatives:
            errors.append(
                f"{prefix}: flexible term must have non-empty 'alternatives' list"
            )
        elif any(not isinstance(alt, str) or not alt for alt in alternatives):
            errors.append(
                f"{prefix}: flexible term alternatives must be non-empty strings"
            )
