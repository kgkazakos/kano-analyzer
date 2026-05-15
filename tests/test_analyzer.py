"""Tests for the main analyzer."""
from __future__ import annotations

from kano_analyzer.analyzer import analyze
from kano_analyzer.models import KanoCategory, KanoResponse, ResponsePair


def _pairs_for_category(feature_id: str, func, dysf, n: int = 5):
    return [
        ResponsePair(f"R{i}", feature_id, func, dysf) for i in range(1, n + 1)
    ]


def test_analyze_empty_returns_empty_result():
    result = analyze([])
    assert result.n_respondents == 0
    assert result.n_features == 0
    assert result.features == []


def test_analyze_single_must_be_feature():
    pairs = _pairs_for_category("sso", KanoResponse.EXPECT, KanoResponse.DISLIKE)
    result = analyze(pairs)
    assert result.n_features == 1
    assert result.n_respondents == 5
    feature = result.features[0]
    assert feature.feature_id == "sso"
    assert feature.category == KanoCategory.MUST_BE
    assert feature.dissatisfaction_coefficient == -1.0
    assert feature.satisfaction_coefficient == 0.0


def test_analyze_multiple_features():
    pairs = (
        _pairs_for_category("sso", KanoResponse.EXPECT, KanoResponse.DISLIKE)
        + _pairs_for_category("dark", KanoResponse.LIKE, KanoResponse.NEUTRAL)
    )
    result = analyze(pairs)
    assert result.n_features == 2
    cats = {f.feature_id: f.category for f in result.features}
    assert cats["sso"] == KanoCategory.MUST_BE
    assert cats["dark"] == KanoCategory.ATTRACTIVE


def test_analyze_feature_names_propagated():
    pairs = _pairs_for_category("sso", KanoResponse.EXPECT, KanoResponse.DISLIKE)
    result = analyze(pairs, feature_names={"sso": "Single Sign-On"})
    assert result.features[0].feature_name == "Single Sign-On"


def test_analyze_features_sorted_by_cs_plus_desc():
    pairs = (
        _pairs_for_category("must", KanoResponse.EXPECT, KanoResponse.DISLIKE)
        + _pairs_for_category("attract", KanoResponse.LIKE, KanoResponse.NEUTRAL)
        + _pairs_for_category("oned", KanoResponse.LIKE, KanoResponse.DISLIKE)
    )
    result = analyze(pairs)
    cs_pluses = [f.satisfaction_coefficient for f in result.features]
    assert cs_pluses == sorted(cs_pluses, reverse=True)


def test_analyze_detects_bimodal():
    # 5 must-be, 5 attractive — perfectly bimodal
    pairs = (
        _pairs_for_category("split", KanoResponse.EXPECT, KanoResponse.DISLIKE, n=5)
        + _pairs_for_category("split", KanoResponse.LIKE, KanoResponse.NEUTRAL, n=5)
    )
    # Need distinct respondent IDs across the two halves
    for i, p in enumerate(pairs):
        p.respondent_id = f"R{i+1}"
    result = analyze(pairs)
    feature = result.features[0]
    assert feature.is_bimodal
    assert "split" in result.bimodal_features


def test_analyze_distribution_sums_to_one():
    pairs = _pairs_for_category("sso", KanoResponse.EXPECT, KanoResponse.DISLIKE)
    result = analyze(pairs)
    feature = result.features[0]
    total = sum(feature.category_distribution.values())
    assert abs(total - 1.0) < 1e-6


def test_analyze_weighted_rule():
    """Weighted rule should let high-weight responses dominate the mode."""
    pairs = [
        ResponsePair("R1", "f", KanoResponse.LIKE, KanoResponse.NEUTRAL, weight=10.0),
        ResponsePair("R2", "f", KanoResponse.EXPECT, KanoResponse.DISLIKE, weight=1.0),
        ResponsePair("R3", "f", KanoResponse.EXPECT, KanoResponse.DISLIKE, weight=1.0),
    ]
    result = analyze(pairs, rule="weighted")
    # Single weighted attractive (10) vs two must-be (1+1=2) → attractive wins
    assert result.features[0].category == KanoCategory.ATTRACTIVE


def test_analyze_result_serializes_to_dict():
    pairs = _pairs_for_category("sso", KanoResponse.EXPECT, KanoResponse.DISLIKE)
    result = analyze(pairs)
    data = result.to_dict()
    assert data["n_features"] == 1
    assert data["features"][0]["category"] == "M"
    assert data["features"][0]["interpretation"] is None  # not enriched
