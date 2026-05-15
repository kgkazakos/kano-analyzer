"""Main Kano analysis orchestrator.

Reads a list of ResponsePair objects (one per respondent x feature), classifies
each via the canonical evaluation table, then aggregates per feature using the
configured rule (mode, weighted mode, or continuous mean coefficient).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Optional

from .coefficients import compute_coefficients
from .evaluation import classify_pair
from .models import (
    FeatureClassification,
    KanoAnalysisResult,
    KanoCategory,
    ResponsePair,
)


def _category_counts(
    classifications: list[KanoCategory], weights: Optional[list[float]] = None
) -> dict[KanoCategory, float]:
    """Tally (optionally weighted) category counts."""
    counts: dict[KanoCategory, float] = defaultdict(float)
    if weights is None:
        weights = [1.0] * len(classifications)
    for cat, w in zip(classifications, weights):
        counts[cat] += w
    return dict(counts)


def _is_bimodal(distribution: dict[str, float], threshold: float = 0.10) -> bool:
    """Return True when the top two categories are within `threshold` of each
    other AND each holds at least 25 % of responses.
    """
    if len(distribution) < 2:
        return False
    sorted_vals = sorted(distribution.values(), reverse=True)
    top, second = sorted_vals[0], sorted_vals[1]
    if second < 0.25:
        return False
    return (top - second) < threshold


def analyze(
    pairs: list[ResponsePair],
    feature_names: Optional[dict[str, str]] = None,
    rule: str = "mode",
) -> KanoAnalysisResult:
    """Run a Kano analysis on a list of response pairs.

    Args:
        pairs: Flat list of ResponsePair objects.
        feature_names: Optional mapping feature_id -> human-readable name.
        rule: Aggregation rule. "mode" (default), "weighted" (uses
            ResponsePair.weight), or "continuous" (currently treated as mode
            for category selection but exposes coefficients prominently).

    Returns:
        A KanoAnalysisResult with one FeatureClassification per feature.
    """
    if not pairs:
        return KanoAnalysisResult(
            features=[], n_respondents=0, n_features=0, aggregation_rule=rule
        )
    if rule not in {"mode", "weighted", "continuous"}:
        raise ValueError(f"Unknown rule: {rule}")

    feature_names = feature_names or {}

    # Group response pairs by feature
    by_feature: dict[str, list[ResponsePair]] = defaultdict(list)
    respondent_ids: set[str] = set()
    for p in pairs:
        by_feature[p.feature_id].append(p)
        respondent_ids.add(p.respondent_id)

    features: list[FeatureClassification] = []
    bimodal: list[str] = []

    for feature_id, feat_pairs in by_feature.items():
        classifications = [classify_pair(p) for p in feat_pairs]
        weights = [p.weight for p in feat_pairs] if rule == "weighted" else None
        counts = _category_counts(classifications, weights)

        # Normalize to distribution for reporting
        total = sum(counts.values())
        distribution = (
            {c.value: round(v / total, 4) for c, v in counts.items()}
            if total > 0
            else {}
        )

        # Mode (modal category). Tie-break alphabetically for determinism.
        if counts:
            modal_category = max(counts.items(), key=lambda kv: (kv[1], -ord(kv[0].value[0])))[0]
        else:
            modal_category = KanoCategory.QUESTIONABLE

        cs_plus, cs_minus = compute_coefficients(counts)
        bimodal_flag = _is_bimodal(distribution)
        if bimodal_flag:
            bimodal.append(feature_id)

        features.append(
            FeatureClassification(
                feature_id=feature_id,
                feature_name=feature_names.get(feature_id, feature_id),
                category=modal_category,
                category_distribution=distribution,
                satisfaction_coefficient=round(cs_plus, 4),
                dissatisfaction_coefficient=round(cs_minus, 4),
                n_responses=len(feat_pairs),
                rule=rule,
                is_bimodal=bimodal_flag,
            )
        )

    # Sort features by CS+ descending for readability
    features.sort(key=lambda f: f.satisfaction_coefficient, reverse=True)

    return KanoAnalysisResult(
        features=features,
        n_respondents=len(respondent_ids),
        n_features=len(by_feature),
        aggregation_rule=rule,
        bimodal_features=bimodal,
        metadata={"total_responses": len(pairs)},
    )
