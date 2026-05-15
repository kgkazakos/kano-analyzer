"""Tests for the LLM enrichment layer.

These tests do not hit external APIs. They verify backend selection logic,
graceful fallback when no backend is available, and that mocked enrichment
populates the right fields on FeatureClassification.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from kano_analyzer.llm import (
    DEFAULT_PRIORITY,
    SUPPORTED_BACKENDS,
    EnrichmentResult,
    detect_available_backends,
    enrich_feature,
    enrich_results,
    select_backend,
)
from kano_analyzer.models import FeatureClassification, KanoCategory


def _make_feature():
    return FeatureClassification(
        feature_id="sso",
        feature_name="SSO",
        category=KanoCategory.MUST_BE,
        category_distribution={"M": 0.8, "I": 0.2},
        satisfaction_coefficient=0.1,
        dissatisfaction_coefficient=-0.8,
        n_responses=20,
    )


def _clear_keys(monkeypatch):
    for env in SUPPORTED_BACKENDS.values():
        monkeypatch.delenv(env, raising=False)


def test_detect_available_backends_none(monkeypatch):
    _clear_keys(monkeypatch)
    assert detect_available_backends() == []


def test_detect_available_backends_anthropic(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    available = detect_available_backends()
    assert "anthropic/claude-opus-4-7" in available


def test_detect_available_backends_all_three(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k1")
    monkeypatch.setenv("GEMINI_API_KEY", "k2")
    monkeypatch.setenv("OPENAI_API_KEY", "k3")
    available = detect_available_backends()
    assert set(available) == set(DEFAULT_PRIORITY)


def test_select_backend_none_available(monkeypatch):
    _clear_keys(monkeypatch)
    assert select_backend() is None


def test_select_backend_uses_priority(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    # Only OpenAI is available, so it must be selected
    assert select_backend() == "openai/gpt-5.5"


def test_select_backend_anthropic_first_when_all_available(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k1")
    monkeypatch.setenv("GEMINI_API_KEY", "k2")
    monkeypatch.setenv("OPENAI_API_KEY", "k3")
    assert select_backend() == "anthropic/claude-opus-4-7"


def test_select_backend_preferred_used_if_available(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k1")
    monkeypatch.setenv("GEMINI_API_KEY", "k2")
    assert select_backend("gemini/gemini-3.1-pro") == "gemini/gemini-3.1-pro"


def test_select_backend_preferred_falls_back_when_unavailable(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    # User asks for Gemini but only OpenAI is configured
    assert select_backend("gemini/gemini-3.1-pro") == "openai/gpt-5.5"


def test_enrich_results_no_backend_returns_unchanged(monkeypatch):
    _clear_keys(monkeypatch)
    features = [_make_feature()]
    out = enrich_results(features)
    assert out is features
    assert features[0].interpretation is None


def test_enrich_feature_populates_fields_when_lm_succeeds():
    """With a mocked DSPy LM, enrichment should populate the narrative fields."""
    feature = _make_feature()
    fake_predictor = MagicMock()
    fake_result = MagicMock()
    fake_result.interpretation = "This is a must-be feature; absence will hurt."
    fake_result.strategic_recommendation = "Ensure baseline quality, then move on."
    fake_result.caveats = "Small n; revisit after a wider rollout."
    fake_predictor.return_value = fake_result

    with patch("kano_analyzer.llm.HAS_DSPY", True), \
         patch("kano_analyzer.llm.dspy") as mock_dspy:
        mock_dspy.ChainOfThought.return_value = fake_predictor
        mock_dspy.context.return_value.__enter__ = MagicMock()
        mock_dspy.context.return_value.__exit__ = MagicMock(return_value=False)

        fake_lm = MagicMock()
        result = enrich_feature(feature, "anthropic/claude-opus-4-7", lm=fake_lm)

    assert isinstance(result, EnrichmentResult)
    assert "must-be" in result.interpretation
    assert result.backend_used == "anthropic/claude-opus-4-7"


def test_enrich_results_does_not_crash_when_dspy_missing(monkeypatch):
    """If dspy is unavailable, enrichment must be a no-op rather than raising."""
    _clear_keys(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k1")
    features = [_make_feature()]
    with patch("kano_analyzer.llm.HAS_DSPY", False):
        out = enrich_results(features)
    assert out[0].interpretation is None
