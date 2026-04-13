"""Tests for adlib.term_match — Term Accuracy module."""

from __future__ import annotations

import pytest

from adlib.term_match import compute_term_accuracy, find_term


# ---------------------------------------------------------------------------
# find_term: exact type
# ---------------------------------------------------------------------------


class TestFindTermExact:
    """Tests for find_term with type='exact'."""

    def test_exact_match_found(self):
        """Exact term present in text → True."""
        assert find_term("Dockerを使ってデプロイする", "Docker", "exact") is True

    def test_exact_katakana_not_found(self):
        """Katakana version does NOT satisfy exact match (ドッカー ≠ Docker)."""
        assert find_term("ドッカーを使ってデプロイする", "Docker", "exact") is False

    def test_exact_case_sensitive(self):
        """Case matters: 'docker' ≠ 'Docker'."""
        assert find_term("dockerを使ってデプロイする", "Docker", "exact") is False

    def test_exact_boundary_blocks_compound(self):
        """DockerCompose is a single ASCII token → Docker boundary fails."""
        assert find_term("DockerComposeで構築", "Docker", "exact") is False

    def test_exact_boundary_allows_hyphen(self):
        """Hyphen is 'other' category → Docker boundary OK in Docker-compose."""
        assert find_term("Docker-composeで構築", "Docker", "exact") is True

    def test_exact_boundary_blocks_katakana_partial(self):
        """デプロイメント is one katakana token → デプロイ boundary fails."""
        assert find_term("デプロイメントが完了", "デプロイ", "exact") is False

    def test_exact_term_at_end_of_string(self):
        """Term at the very end of text → True (right boundary is string end)."""
        assert find_term("コンテナはDocker", "Docker", "exact") is True


# ---------------------------------------------------------------------------
# find_term: flexible type
# ---------------------------------------------------------------------------


class TestFindTermFlexible:
    """Tests for find_term with type='flexible'."""

    def test_flexible_primary_matches(self):
        """Primary text found → True (alternatives not needed)."""
        assert (
            find_term(
                "デプロイを実行する",
                "デプロイ",
                "flexible",
                alternatives=["deploy"],
            )
            is True
        )

    def test_flexible_alternative_matches(self):
        """Alternative found → True."""
        assert (
            find_term(
                "deployを実行する",
                "デプロイ",
                "flexible",
                alternatives=["deploy"],
            )
            is True
        )

    def test_flexible_no_match(self):
        """Neither primary nor alternatives found → False."""
        assert (
            find_term(
                "ビルドを実行する",
                "デプロイ",
                "flexible",
                alternatives=["deploy"],
            )
            is False
        )


# ---------------------------------------------------------------------------
# compute_term_accuracy
# ---------------------------------------------------------------------------


class TestComputeTermAccuracy:
    """Tests for compute_term_accuracy."""

    def test_all_correct(self):
        """All terms matched → accuracy 1.0."""
        output = "Dockerを使ってデプロイする"
        terms = [
            {"text": "Docker", "type": "exact"},
            {"text": "デプロイ", "type": "flexible", "alternatives": ["deploy"]},
        ]
        result = compute_term_accuracy(output, terms)
        assert result["term_accuracy"] == 1.0
        assert result["exact_term_accuracy"] == 1.0
        assert result["flexible_term_accuracy"] == 1.0
        assert all(d["matched"] for d in result["details"])

    def test_partial(self):
        """1 of 2 terms matched → accuracy 0.5."""
        output = "ドッカーを使ってデプロイする"
        terms = [
            {"text": "Docker", "type": "exact"},
            {"text": "デプロイ", "type": "flexible", "alternatives": ["deploy"]},
        ]
        result = compute_term_accuracy(output, terms)
        assert result["term_accuracy"] == 0.5
        assert result["exact_term_accuracy"] == 0.0
        assert result["flexible_term_accuracy"] == 1.0

    def test_no_terms(self):
        """Empty term list → accuracy 1.0 (vacuous truth)."""
        result = compute_term_accuracy("何かの文章", [])
        assert result["term_accuracy"] == 1.0
        assert result["exact_term_accuracy"] == 1.0
        assert result["flexible_term_accuracy"] == 1.0
        assert result["details"] == []

    def test_matched_variant_set_correctly(self):
        """When flexible term matches via alternative, matched_variant is set."""
        output = "deployを実行する"
        terms = [
            {"text": "デプロイ", "type": "flexible", "alternatives": ["deploy"]},
        ]
        result = compute_term_accuracy(output, terms)
        detail = result["details"][0]
        assert detail["matched"] is True
        assert detail["matched_variant"] == "deploy"

    def test_matched_variant_not_set_for_primary(self):
        """When flexible term matches via primary text, no matched_variant."""
        output = "デプロイを実行する"
        terms = [
            {"text": "デプロイ", "type": "flexible", "alternatives": ["deploy"]},
        ]
        result = compute_term_accuracy(output, terms)
        detail = result["details"][0]
        assert detail["matched"] is True
        assert "matched_variant" not in detail
