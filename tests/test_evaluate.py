"""Tests for adlib.evaluate — Main evaluation script."""

from __future__ import annotations

import pytest

from adlib.evaluate import compute_cer_for_case, evaluate_all


# ---------------------------------------------------------------------------
# compute_cer_for_case
# ---------------------------------------------------------------------------


class TestComputeCerForCase:
    """Tests for compute_cer_for_case."""

    def test_perfect_match(self):
        """CER = 0.0 when output matches reference exactly."""
        case = {
            "id": "dev-001",
            "reference": "Dockerを使ってデプロイする",
            "terms": [
                {"text": "Docker", "type": "exact"},
                {
                    "text": "デプロイ",
                    "type": "flexible",
                    "alternatives": ["deploy"],
                },
            ],
        }
        result = compute_cer_for_case("Dockerを使ってデプロイする", case)
        assert result["cer"] == 0.0

    def test_flexible_term_no_penalty(self):
        """'deploy' in output when reference has 'デプロイ' → CER = 0.0.

        Flexible replacement converts 'deploy' → 'デプロイ' before CER calc.
        """
        case = {
            "id": "dev-002",
            "reference": "Dockerを使ってデプロイする",
            "terms": [
                {"text": "Docker", "type": "exact"},
                {
                    "text": "デプロイ",
                    "type": "flexible",
                    "alternatives": ["deploy"],
                },
            ],
        }
        result = compute_cer_for_case("Dockerを使ってdeployする", case)
        assert result["cer"] == 0.0

    def test_exact_term_penalty(self):
        """'ドッカー' when reference has 'Docker' → CER > 0."""
        case = {
            "id": "dev-003",
            "reference": "Dockerを使ってデプロイする",
            "terms": [
                {"text": "Docker", "type": "exact"},
                {
                    "text": "デプロイ",
                    "type": "flexible",
                    "alternatives": ["deploy"],
                },
            ],
        }
        result = compute_cer_for_case("ドッカーを使ってデプロイする", case)
        assert result["cer"] > 0

    def test_cer_clamp(self):
        """Very long wrong output → CER ≤ 1.0 (clamped)."""
        case = {
            "id": "dev-004",
            "reference": "短い文",
            "terms": [],
        }
        # Very long wrong output should not exceed 1.0
        result = compute_cer_for_case("あ" * 1000, case)
        assert result["cer"] <= 1.0


# ---------------------------------------------------------------------------
# evaluate_all
# ---------------------------------------------------------------------------


class TestEvaluateAll:
    """Tests for evaluate_all."""

    def test_full_evaluation(self):
        """Two cases, check overall CER, term_accuracy, composite_score, structure."""
        cases = [
            {
                "id": "dev-001",
                "category": "infra",
                "reference": "Dockerを使ってデプロイする",
                "terms": [
                    {"text": "Docker", "type": "exact"},
                    {
                        "text": "デプロイ",
                        "type": "flexible",
                        "alternatives": ["deploy"],
                    },
                ],
            },
            {
                "id": "dev-002",
                "category": "frontend",
                "reference": "Next.jsでビルドする",
                "terms": [
                    {"text": "Next.js", "type": "exact"},
                ],
            },
        ]
        outputs = {
            "dev-001": "Dockerを使ってデプロイする",
            "dev-002": "Next.jsでビルドする",
        }
        results = evaluate_all(cases, outputs, model_name="test-model")

        # Check overall structure
        assert results["version"] == "1.0.0"
        assert results["model"] == "test-model"
        assert "date" in results

        o = results["overall"]
        assert o["cer"] == 0.0
        assert o["term_accuracy"] == 1.0
        assert o["composite_score"] == pytest.approx(1.0)
        assert o["num_test_cases"] == 2
        assert o["num_terms"] == 3

        # Check by_category
        assert "infra" in results["by_category"]
        assert "frontend" in results["by_category"]

        # Check per_case
        assert len(results["per_case"]) == 2
        assert results["per_case"][0]["id"] == "dev-001"
        assert results["per_case"][0]["cer"] == 0.0

        # Check CI fields exist
        assert "cer_ci_95" in o
        assert "term_accuracy_ci_95" in o
        assert len(o["cer_ci_95"]) == 2
        assert len(o["term_accuracy_ci_95"]) == 2

    def test_partial_accuracy(self):
        """One case correct, one wrong → term_accuracy = 0.5."""
        cases = [
            {
                "id": "dev-001",
                "category": "infra",
                "reference": "Dockerを使う",
                "terms": [
                    {"text": "Docker", "type": "exact"},
                ],
            },
            {
                "id": "dev-002",
                "category": "infra",
                "reference": "Vercelにデプロイする",
                "terms": [
                    {"text": "Vercel", "type": "exact"},
                ],
            },
        ]
        outputs = {
            "dev-001": "Dockerを使う",
            "dev-002": "バーサルにデプロイする",
        }
        results = evaluate_all(cases, outputs, model_name="test-model")

        o = results["overall"]
        assert o["term_accuracy"] == 0.5
        # CER should be > 0 because second case has errors
        assert o["cer"] > 0
        # Composite score should be between 0 and 1
        assert 0 < o["composite_score"] < 1
