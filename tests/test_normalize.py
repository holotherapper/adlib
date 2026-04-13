"""Tests for adlib.normalize module."""

import pytest

from adlib.normalize import normalize_text, replace_flexible_terms


# =============================================================================
# normalize_text tests
# =============================================================================


class TestNormalizeTextNFC:
    """NFC normalization tests."""

    def test_nfc_composed_katakana(self):
        """Decomposed katakana (が = カ+゙) should be composed to single char (ガ)."""
        # U+30AB (カ) + U+3099 (combining dakuten) → U+30AC (ガ)
        decomposed = "\u30AB\u3099"
        result = normalize_text(decomposed)
        assert result == "\u30AC"  # ガ (single composed char)

    def test_nfc_already_composed(self):
        """Already-composed text should remain unchanged."""
        text = "ガギグゲゴ"
        assert normalize_text(text) == text

    def test_nfc_latin_with_accents(self):
        """Decomposed Latin accents should be composed."""
        # e + combining acute → é
        decomposed = "e\u0301"
        result = normalize_text(decomposed)
        assert result == "\u00E9"  # é


class TestNormalizeTextFullwidthPreserved:
    """Fullwidth alphanumerics are NOT normalized (kept as penalty targets)."""

    def test_fullwidth_letters_not_normalized(self):
        """Fullwidth letters are preserved as-is."""
        assert normalize_text("ＡＢＣＤ") == "ＡＢＣＤ"

    def test_fullwidth_digits_not_normalized(self):
        """Fullwidth digits are preserved as-is."""
        assert normalize_text("０１２３４５") == "０１２３４５"

    def test_fullwidth_mixed_not_normalized(self):
        """Mixed fullwidth alphanumerics and normal text are preserved as-is."""
        assert normalize_text("Ｎｅｘｔ．ｊｓを使う") == "Ｎｅｘｔ．ｊｓを使う"


class TestNormalizeTextHalfwidthKatakana:
    """Halfwidth katakana are NOT normalized (kept as penalty targets)."""

    def test_halfwidth_katakana_not_normalized(self):
        """Halfwidth katakana are preserved as-is (not normalized)."""
        assert normalize_text("ｶﾀｶﾅ") == "ｶﾀｶﾅ"

    def test_halfwidth_katakana_dakuten_not_normalized(self):
        """Halfwidth katakana with dakuten are also preserved as-is."""
        assert normalize_text("ｶﾞ") == "ｶﾞ"

    def test_halfwidth_katakana_mixed_with_fullwidth(self):
        """Mixed halfwidth and fullwidth katakana are each preserved."""
        assert normalize_text("ドッカー") == "ドッカー"  # fullwidth preserved
        assert normalize_text("ﾄﾞｯｶｰ") == "ﾄﾞｯｶｰ"  # halfwidth preserved


class TestNormalizeTextNewlines:
    """Newline removal tests."""

    def test_remove_lf(self):
        """\\n should be removed."""
        assert normalize_text("行1\n行2") == "行1行2"

    def test_remove_cr(self):
        """\\r should be removed."""
        assert normalize_text("行1\r行2") == "行1行2"

    def test_remove_crlf(self):
        """\\r\\n should be removed."""
        assert normalize_text("行1\r\n行2") == "行1行2"

    def test_remove_multiple_newlines(self):
        """Multiple newlines should all be removed."""
        assert normalize_text("a\n\nb\n\nc") == "abc"


class TestNormalizeTextPreservation:
    """Tests that certain elements are preserved."""

    def test_preserve_spaces(self):
        """Spaces should be preserved."""
        assert normalize_text("Next.js を使う") == "Next.js を使う"

    def test_preserve_punctuation(self):
        """All punctuation is preserved."""
        assert normalize_text("これは、テストです。") == "これは、テストです。"
        assert normalize_text("どうする？") == "どうする？"
        assert normalize_text("すごい！") == "すごい！"

    def test_preserve_case(self):
        """Case should be preserved."""
        assert normalize_text("useEffect") == "useEffect"

    def test_preserve_long_vowel_mark(self):
        """Long vowel mark (ー) should be preserved."""
        assert normalize_text("サーバー") == "サーバー"

    def test_preserve_kanji(self):
        """Kanji should be preserved."""
        assert normalize_text("空配列") == "空配列"


class TestNormalizeTextCombined:
    """Tests combining multiple normalizations."""

    def test_fullwidth_and_newline(self):
        """Fullwidth preserved, only newlines removed."""
        assert normalize_text("Ｎｅｘｔ．ｊｓ\nテスト") == "Ｎｅｘｔ．ｊｓテスト"

    def test_halfwidth_katakana_and_fullwidth_ascii(self):
        """Both halfwidth katakana and fullwidth alphanumerics are preserved."""
        assert normalize_text("ｻｰﾊﾞｰはＳｅｒｖｅｒ") == "ｻｰﾊﾞｰはＳｅｒｖｅｒ"


# =============================================================================
# replace_flexible_terms tests
# =============================================================================


# Helper: sample term entries
def _flex_term(text: str, alternatives: list[str]) -> dict:
    return {
        "text": text,
        "alternatives": alternatives,
        "type": "flexible",
    }


def _exact_term(text: str, alternatives: list[str]) -> dict:
    return {
        "text": text,
        "alternatives": alternatives,
        "type": "exact",
    }


class TestReplaceFlexibleTermsBasic:
    """Basic flexible term replacement."""

    def test_basic_replacement(self):
        """A simple flexible alternative should be replaced with reference."""
        terms = [_flex_term("デプロイ", ["ディプロイ"])]
        result = replace_flexible_terms("ディプロイする", terms)
        assert result == "デプロイする"

    def test_no_match(self):
        """Text without any matching alternatives should remain unchanged."""
        terms = [_flex_term("デプロイ", ["ディプロイ"])]
        result = replace_flexible_terms("ビルドする", terms)
        assert result == "ビルドする"

    def test_reference_itself_not_replaced(self):
        """The reference form itself should not be altered."""
        terms = [_flex_term("デプロイ", ["ディプロイ"])]
        result = replace_flexible_terms("デプロイする", terms)
        assert result == "デプロイする"


class TestReplaceFlexibleTermsLongestMatch:
    """Longest match first ordering."""

    def test_longest_match_first(self):
        """Longer alternative 'サーバーレス' should match before shorter 'サーバー'."""
        terms = [
            _flex_term("serverless", ["サーバーレス"]),
            _flex_term("server", ["サーバー"]),
        ]
        result = replace_flexible_terms("サーバーレスを使う", terms)
        assert result == "serverlessを使う"

    def test_shorter_match_still_works(self):
        """Shorter alternative should match when the longer one is not present."""
        terms = [
            _flex_term("serverless", ["サーバーレス"]),
            _flex_term("server", ["サーバー"]),
        ]
        result = replace_flexible_terms("サーバーを使う", terms)
        assert result == "serverを使う"


class TestReplaceFlexibleTermsExactSkipped:
    """Exact terms should NOT be replaced."""

    def test_exact_term_not_replaced(self):
        """Terms with type='exact' should not have their alternatives replaced."""
        terms = [_exact_term("Docker", ["ドッカー"])]
        result = replace_flexible_terms("ドッカーを使う", terms)
        assert result == "ドッカーを使う"


class TestReplaceFlexibleTermsBoundary:
    """Boundary condition tests."""

    def test_boundary_blocks_partial_katakana(self):
        """デプロイ should NOT match within デプロイメント (same category continues)."""
        terms = [_flex_term("deploy", ["デプロイ"])]
        result = replace_flexible_terms("デプロイメントする", terms)
        assert result == "デプロイメントする"

    def test_boundary_allows_different_category(self):
        """デプロイ followed by hiragana (different category) should match."""
        terms = [_flex_term("deploy", ["デプロイ"])]
        result = replace_flexible_terms("デプロイする", terms)
        assert result == "deployする"

    def test_boundary_at_start_of_string(self):
        """Match at start of string should succeed (start = boundary)."""
        terms = [_flex_term("deploy", ["デプロイ"])]
        result = replace_flexible_terms("デプロイ完了", terms)
        assert result == "deploy完了"

    def test_boundary_at_end_of_string(self):
        """Match at end of string should succeed (end = boundary)."""
        terms = [_flex_term("deploy", ["デプロイ"])]
        result = replace_flexible_terms("完了デプロイ", terms)
        assert result == "完了deploy"

    def test_boundary_ascii_blocks_partial(self):
        """'server' should NOT match within 'serverless' (same ASCII category)."""
        terms = [_flex_term("サーバー", ["server"])]
        result = replace_flexible_terms("serverlessを使う", terms)
        assert result == "serverlessを使う"

    def test_boundary_ascii_allows_isolated(self):
        """'server' followed by different category should match."""
        terms = [_flex_term("サーバー", ["server"])]
        result = replace_flexible_terms("serverを使う", terms)
        assert result == "サーバーを使う"


class TestReplaceFlexibleTermsLockedRegions:
    """Locked regions should not be re-replaced."""

    def test_locked_region_not_re_replaced(self):
        """Once a term is replaced, the replacement text should not be matched again.

        If 'A' → reference 'BC', and there is also a term where 'BC' is an alternative,
        the replaced 'BC' should NOT be matched by the second term.
        """
        terms = [
            _flex_term("ビーシー", ["BC"]),   # BC → ビーシー
            _flex_term("XYZ", ["ビーシー"]),   # ビーシー → XYZ
        ]
        # "BCを使う" → "ビーシーを使う" (BC matched)
        # The replaced ビーシー should NOT be re-replaced to XYZ.
        result = replace_flexible_terms("BCを使う", terms)
        assert result == "ビーシーを使う"

    def test_multiple_replacements_no_overlap(self):
        """Multiple non-overlapping replacements should all succeed."""
        terms = [
            _flex_term("deploy", ["デプロイ"]),
            _flex_term("build", ["ビルド"]),
        ]
        result = replace_flexible_terms("デプロイしてビルドする", terms)
        assert result == "deployしてbuildする"
