"""LLM enrichment layer for Kano analysis results.

By default, kano-analyzer enables LLM enrichment when at least one of the three
supported backends has its API key available. The rule-based classification
runs identically with or without enrichment — the LLM only adds narrative
interpretation, strategic framing, and explicit caveats. Enriched fields
return None when LLM enrichment is disabled or unavailable, keeping the JSON
contract stable.

The three supported backends:
    - anthropic/claude-opus-4-7
    - gemini/gemini-3.1-pro
    - openai/gpt-5.5

These are LiteLLM model strings. Users can override via --llm-backend.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

# Module-level conditional imports so unittest.mock can patch them.
try:  # pragma: no cover - import guard
    import dspy  # type: ignore
    HAS_DSPY = True
except Exception:  # pragma: no cover
    dspy = None  # type: ignore
    HAS_DSPY = False

try:  # pragma: no cover
    import litellm  # type: ignore
    HAS_LITELLM = True
except Exception:  # pragma: no cover
    litellm = None  # type: ignore
    HAS_LITELLM = False

from .models import FeatureClassification

logger = logging.getLogger(__name__)


SUPPORTED_BACKENDS = {
    "anthropic/claude-opus-4-7": "ANTHROPIC_API_KEY",
    "gemini/gemini-3.1-pro": "GEMINI_API_KEY",
    "openai/gpt-5.5": "OPENAI_API_KEY",
}

DEFAULT_PRIORITY = [
    "anthropic/claude-opus-4-7",
    "gemini/gemini-3.1-pro",
    "openai/gpt-5.5",
]


@dataclass
class EnrichmentResult:
    """Output of LLM enrichment for a single feature."""

    interpretation: str
    strategic_recommendation: str
    caveats: str
    backend_used: str


def detect_available_backends() -> list[str]:
    """Return the list of LiteLLM model strings whose API key is present."""
    return [b for b, env in SUPPORTED_BACKENDS.items() if os.getenv(env)]


def select_backend(preferred: Optional[str] = None) -> Optional[str]:
    """Pick a backend.

    If `preferred` is set and its key is available, use it. Otherwise fall
    through the default priority list. Returns None if no backend is
    available.
    """
    available = set(detect_available_backends())
    if preferred:
        if preferred in available:
            return preferred
        logger.warning(
            "Preferred backend %s has no API key set; falling back to "
            "auto-detection.",
            preferred,
        )
    for candidate in DEFAULT_PRIORITY:
        if candidate in available:
            return candidate
    return None


class KanoInterpretation(dspy.Signature if HAS_DSPY else object):  # type: ignore[misc]
    """Given a Kano-classified feature, produce a short narrative interpretation,
    one strategic recommendation, and an explicit caveat about the limits of
    Kano analysis. Be concrete; avoid generic management-speak.
    """

    if HAS_DSPY:
        feature_name = dspy.InputField(desc="Human-readable name of the feature.")
        category = dspy.InputField(desc="Kano category label (e.g. Must-be).")
        cs_plus = dspy.InputField(desc="Satisfaction coefficient (0 to 1).")
        cs_minus = dspy.InputField(desc="Dissatisfaction coefficient (-1 to 0).")
        n_responses = dspy.InputField(desc="Number of survey respondents.")
        distribution = dspy.InputField(
            desc="JSON-like string of category distribution shares."
        )
        is_bimodal = dspy.InputField(desc="True if responses are bi-modal.")

        interpretation = dspy.OutputField(
            desc=(
                "2-3 sentence interpretation of what the category and "
                "coefficients mean in practice for this feature."
            )
        )
        strategic_recommendation = dspy.OutputField(
            desc=(
                "One concrete recommendation a product team could act on. "
                "Avoid generic advice."
            )
        )
        caveats = dspy.OutputField(
            desc=(
                "Honest limitations: sample size, bimodality, scope drift, "
                "or instrument issues that would change this read."
            )
        )


def _make_lm(backend: str):  # pragma: no cover - external services
    """Construct a DSPy LM for the given backend. Network is required."""
    if not HAS_DSPY or not HAS_LITELLM:
        raise RuntimeError("dspy-ai and litellm must be installed for LLM enrichment.")
    return dspy.LM(model=backend, max_tokens=600, temperature=0.3)


def enrich_feature(
    feature: FeatureClassification,
    backend: str,
    lm=None,
) -> Optional[EnrichmentResult]:
    """Enrich a single FeatureClassification with LLM-generated narrative.

    Returns None on failure rather than raising — enrichment is best-effort and
    must never block the rule-based output.
    """
    if not HAS_DSPY:
        logger.warning("dspy-ai not available; skipping enrichment.")
        return None
    try:
        if lm is None:
            lm = _make_lm(backend)
        with dspy.context(lm=lm):
            predictor = dspy.ChainOfThought(KanoInterpretation)
            result = predictor(
                feature_name=feature.feature_name,
                category=feature.category.label,
                cs_plus=str(feature.satisfaction_coefficient),
                cs_minus=str(feature.dissatisfaction_coefficient),
                n_responses=str(feature.n_responses),
                distribution=str(feature.category_distribution),
                is_bimodal=str(feature.is_bimodal),
            )
        return EnrichmentResult(
            interpretation=getattr(result, "interpretation", "").strip(),
            strategic_recommendation=getattr(result, "strategic_recommendation", "").strip(),
            caveats=getattr(result, "caveats", "").strip(),
            backend_used=backend,
        )
    except Exception as exc:  # pragma: no cover - external failures
        logger.warning("LLM enrichment failed for %s: %s", feature.feature_id, exc)
        return None


def enrich_results(
    features: list[FeatureClassification],
    backend: Optional[str] = None,
) -> list[FeatureClassification]:
    """Enrich every feature in place. Returns the same list for chaining.

    If no backend is available, features are returned unmodified with their
    enrichment fields set to None.
    """
    chosen = select_backend(backend)
    if chosen is None:
        logger.info(
            "No LLM backend available (no API keys detected). Returning "
            "rule-based results only."
        )
        return features

    lm = None
    try:
        lm = _make_lm(chosen)
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not initialise LLM %s: %s", chosen, exc)
        return features

    for feature in features:
        result = enrich_feature(feature, chosen, lm=lm)
        if result is not None:
            feature.interpretation = result.interpretation
            feature.strategic_recommendation = result.strategic_recommendation
            feature.caveats = result.caveats
            feature.llm_backend_used = result.backend_used
    return features
