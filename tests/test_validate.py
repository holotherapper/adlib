"""Tests for adlib.validate module."""

import pytest

from adlib.validate import validate_test_cases


def _make_valid_case(**overrides):
    """Helper to create a valid test case dict, with optional overrides."""
    case = {
        "id": "test_001",
        "audio": "audio/test_001.wav",
        "reference": "Kubernetesクラスタをデプロイする",
        "terms": [
            {"text": "Kubernetes", "type": "exact"},
            {"text": "デプロイ", "type": "flexible", "alternatives": ["deploy"]},
        ],
        "category": "infra",
        "speaker_id": "sp01",
    }
    case.update(overrides)
    return case


class TestValidCases:
    """Valid cases should produce no errors."""

    def test_single_valid_case_returns_empty_list(self):
        cases = [_make_valid_case()]
        errors = validate_test_cases(cases)
        assert errors == []

    def test_multiple_valid_cases_returns_empty_list(self):
        cases = [
            _make_valid_case(id="test_001"),
            _make_valid_case(id="test_002"),
        ]
        errors = validate_test_cases(cases)
        assert errors == []

    def test_all_valid_categories(self):
        valid_categories = ["infra", "frontend", "backend", "cli", "concept", "mixed"]
        cases = [
            _make_valid_case(id=f"test_{i}", category=cat)
            for i, cat in enumerate(valid_categories)
        ]
        errors = validate_test_cases(cases)
        assert errors == []


class TestMissingFields:
    """Missing required fields should produce errors."""

    @pytest.mark.parametrize(
        "field",
        ["id", "audio", "reference", "terms", "category", "speaker_id"],
    )
    def test_missing_required_field(self, field):
        case = _make_valid_case()
        del case[field]
        errors = validate_test_cases([case])
        assert len(errors) >= 1
        assert any(field in e for e in errors)


class TestDuplicateId:
    """Duplicate IDs should produce errors."""

    def test_duplicate_id_detected(self):
        cases = [
            _make_valid_case(id="dup_001"),
            _make_valid_case(id="dup_001"),
        ]
        errors = validate_test_cases(cases)
        assert len(errors) >= 1
        assert any("dup_001" in e for e in errors)

    def test_no_error_for_unique_ids(self):
        cases = [
            _make_valid_case(id="unique_001"),
            _make_valid_case(id="unique_002"),
        ]
        errors = validate_test_cases(cases)
        assert errors == []


class TestInvalidCategory:
    """Invalid category values should produce errors."""

    def test_custom_category_accepted(self):
        case = _make_valid_case(category="database")
        errors = validate_test_cases([case])
        assert errors == []

    def test_empty_string_category(self):
        case = _make_valid_case(category="")
        errors = validate_test_cases([case])
        assert len(errors) >= 1


class TestTermValidation:
    """Term-level validation checks."""

    def test_term_missing_text_field(self):
        case = _make_valid_case(
            terms=[{"type": "exact"}],
            reference="Kubernetes",
        )
        errors = validate_test_cases([case])
        assert len(errors) >= 1
        assert any("text" in e for e in errors)

    def test_term_missing_type_field(self):
        case = _make_valid_case(
            terms=[{"text": "Kubernetes"}],
            reference="Kubernetes",
        )
        errors = validate_test_cases([case])
        assert len(errors) >= 1
        assert any("type" in e for e in errors)

    def test_invalid_term_type(self):
        case = _make_valid_case(
            terms=[{"text": "Kubernetes", "type": "partial"}],
            reference="Kubernetes",
        )
        errors = validate_test_cases([case])
        assert len(errors) >= 1
        assert any("type" in e for e in errors)

    def test_term_text_not_in_reference(self):
        case = _make_valid_case(
            terms=[{"text": "Docker", "type": "exact"}],
            reference="Kubernetesクラスタをデプロイする",
        )
        errors = validate_test_cases([case])
        assert len(errors) >= 1
        assert any("Docker" in e for e in errors)

    def test_term_text_found_in_reference(self):
        case = _make_valid_case(
            terms=[{"text": "Kubernetes", "type": "exact"}],
            reference="Kubernetesクラスタをデプロイする",
        )
        errors = validate_test_cases([case])
        assert errors == []

    def test_flexible_term_without_alternatives(self):
        case = _make_valid_case(
            terms=[{"text": "デプロイ", "type": "flexible"}],
            reference="Kubernetesクラスタをデプロイする",
        )
        errors = validate_test_cases([case])
        assert len(errors) >= 1
        assert any("alternatives" in e.lower() for e in errors)

    def test_flexible_term_with_empty_alternatives(self):
        case = _make_valid_case(
            terms=[{"text": "デプロイ", "type": "flexible", "alternatives": []}],
            reference="Kubernetesクラスタをデプロイする",
        )
        errors = validate_test_cases([case])
        assert len(errors) >= 1
        assert any("alternatives" in e.lower() for e in errors)

    def test_flexible_term_with_valid_alternatives(self):
        case = _make_valid_case(
            terms=[
                {"text": "デプロイ", "type": "flexible", "alternatives": ["deploy"]},
            ],
            reference="Kubernetesクラスタをデプロイする",
        )
        errors = validate_test_cases([case])
        assert errors == []

    def test_exact_term_does_not_require_alternatives(self):
        case = _make_valid_case(
            terms=[{"text": "Kubernetes", "type": "exact"}],
            reference="Kubernetesクラスタをデプロイする",
        )
        errors = validate_test_cases([case])
        assert errors == []


class TestMultipleErrors:
    """Multiple errors in a single case should all be reported."""

    def test_multiple_errors_in_one_case(self):
        case = {
            "id": "bad_001",
            "audio": "audio/bad_001.wav",
            "reference": "Hello world",
            # missing speaker_id
            "category": "invalid_cat",
            "terms": [
                {"text": "missing_term", "type": "exact"},
                {"text": "Hello", "type": "flexible"},
            ],
        }
        errors = validate_test_cases([case])
        # Should have at least 2 errors:
        # 1. missing speaker_id
        # 2. term text "missing_term" not in reference
        # 3. flexible term without alternatives
        assert len(errors) >= 2

    def test_errors_across_multiple_cases(self):
        cases = [
            _make_valid_case(id="ok_001"),
            _make_valid_case(id="bad_001"),
            _make_valid_case(id="bad_001"),  # duplicate id
        ]
        errors = validate_test_cases(cases)
        assert len(errors) >= 1  # duplicate id
