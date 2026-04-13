"""Text normalization module for CER (Character Error Rate) computation.

Provides the following:
- normalize_text(): NFC normalization and newline removal only
- replace_flexible_terms(): Replace flexible term alternatives with reference forms

Normalization is kept minimal. Fullwidth alphanumerics and halfwidth katakana
are NOT normalized (models that output these are lower quality and should
be penalized in CER).
"""

from __future__ import annotations

import re
import unicodedata


def normalize_text(text: str) -> str:
    """Normalize text for CER comparison.

    Processing steps:
    1. NFC normalization (compose decomposed characters)
    2. Newline removal (\\n, \\r)

    NOT normalized (kept as evaluation targets):
    - Punctuation (、。！？)
    - Fullwidth alphanumerics (models that output halfwidth are correct)
    - Halfwidth katakana (models that output fullwidth are correct)
    - Spaces, uppercase/lowercase, long vowel marks
    """
    # Step 1: NFC normalization
    text = unicodedata.normalize("NFC", text)

    # Step 2: Remove newlines
    text = text.replace("\r\n", "").replace("\r", "").replace("\n", "")

    return text


# ---------------------------------------------------------------------------
# Character category helpers (module-level; also used by term_match.py)
# ---------------------------------------------------------------------------

_RE_ASCII = re.compile(r"[a-zA-Z0-9_.+#]")
_RE_KATAKANA = re.compile(r"[\u30A0-\u30FF]")  # includes ー (U+30FC)
_RE_HIRAGANA = re.compile(r"[\u3040-\u309F]")
_RE_KANJI = re.compile(r"[\u4E00-\u9FFF\u3400-\u4DBF]")


def _char_category(ch: str) -> str:
    """Return the character category for boundary detection.

    Categories: 'ascii', 'katakana', 'hiragana', 'kanji', 'other'
    """
    if _RE_ASCII.match(ch):
        return "ascii"
    if _RE_KATAKANA.match(ch):
        return "katakana"
    if _RE_HIRAGANA.match(ch):
        return "hiragana"
    if _RE_KANJI.match(ch):
        return "kanji"
    return "other"


def _check_boundary(text: str, start: int, end: int) -> bool:
    """Check whether the match at text[start:end] satisfies boundary conditions.

    A term matches only when:
    - The character immediately before ``start`` has a different category
      from text[start], or ``start`` is the beginning of the string
    - The character immediately after ``end-1`` has a different category
      from text[end-1], or ``end`` is the end of the string
    """
    # Left boundary
    if start > 0:
        cat_before = _char_category(text[start - 1])
        cat_first = _char_category(text[start])
        if cat_before == cat_first:
            return False

    # Right boundary
    if end < len(text):
        cat_last = _char_category(text[end - 1])
        cat_after = _char_category(text[end])
        if cat_last == cat_after:
            return False

    return True


def replace_flexible_terms(text: str, terms: list[dict]) -> str:
    """Replace flexible term alternatives with their reference forms.

    Only processes terms with ``"type": "flexible"`` (``"exact"`` are skipped).
    Ordered by longest match first, with replaced regions locked to prevent
    re-replacement.

    Args:
        text: Input text (typically model output).
        terms: List of term dicts. Each dict has keys:
            - ``text`` (str): Canonical form (as it appears in reference)
            - ``alternatives`` (list[str]): Alternative surface forms to match
            - ``type`` (str): ``"flexible"`` or ``"exact"``

    Returns:
        Text with flexible alternatives replaced by their reference forms.
    """
    # 1. Collect (alternative, reference) pairs from flexible terms
    pairs: list[tuple[str, str]] = []
    for term in terms:
        if term.get("type") != "flexible":
            continue
        ref = unicodedata.normalize("NFC", term["text"])
        for alt in term.get("alternatives", []):
            pairs.append((unicodedata.normalize("NFC", alt), ref))

    # 2. Sort by alternative length descending (longest match first)
    pairs.sort(key=lambda p: len(p[0]), reverse=True)

    # 3. Manage locked regions as a list of (start, end) intervals
    locked: list[tuple[int, int]] = []

    def _is_locked(start: int, end: int) -> bool:
        """Check whether range [start, end) overlaps with any locked region."""
        for ls, le in locked:
            if start < le and end > ls:
                return True
        return False

    # 4. Scan text for each pair and perform replacements
    for alt, ref in pairs:
        if not alt:
            continue
        search_start = 0
        while True:
            idx = text.find(alt, search_start)
            if idx == -1:
                break
            match_end = idx + len(alt)

            # Skip if overlapping with a locked region
            if _is_locked(idx, match_end):
                search_start = idx + 1
                continue

            # Boundary condition check
            if not _check_boundary(text, idx, match_end):
                search_start = idx + 1
                continue

            # Replace and lock the region
            text = text[:idx] + ref + text[match_end:]
            ref_end = idx + len(ref)
            locked.append((idx, ref_end))

            # Adjust locked region positions after replacement
            shift = len(ref) - len(alt)
            if shift != 0:
                new_locked: list[tuple[int, int]] = []
                for ls, le in locked:
                    if ls == idx and le == ref_end:
                        # Keep the just-added region as is
                        new_locked.append((ls, le))
                    elif ls >= match_end:
                        # Shift regions after the replacement point
                        new_locked.append((ls + shift, le + shift))
                    else:
                        new_locked.append((ls, le))
                locked = new_locked

            # Continue searching after the replaced region
            search_start = ref_end

    return text
