"""Tests for satisfaction / dissatisfaction coefficient calculation."""
from __future__ import annotations

from kano_analyzer.coefficients import coefficient_quadrant, compute_coefficients
from kano_analyzer.models import KanoCategory


def test_compute_coefficients_balanced():
    counts = {
        KanoCategory.ATTRACTIVE: 5,
        KanoCategory.ONE_DIMENSIONAL: 5,
        KanoCategory.MUST_BE: 5,
        KanoCategory.INDIFFERENT: 5,
    }
    cs_plus, cs_minus = compute_coefficients(counts)
    # (A + O) / (A + O + M + I) = 10/20 = 0.5
    # -(O + M) / (A + O + M + I) = -10/20 = -0.5
    assert cs_plus == 0.5
    assert cs_minus == -0.5


def test_compute_coefficients_must_be():
    counts = {KanoCategory.MUST_BE: 8, KanoCategory.INDIFFERENT: 2}
    cs_plus, cs_minus = compute_coefficients(counts)
    assert cs_plus == 0.0  # no A or O
    assert cs_minus == -0.8  # M/10


def test_compute_coefficients_attractive():
    counts = {KanoCategory.ATTRACTIVE: 8, KanoCategory.INDIFFERENT: 2}
    cs_plus, cs_minus = compute_coefficients(counts)
    assert cs_plus == 0.8
    assert cs_minus == 0.0


def test_compute_coefficients_empty():
    cs_plus, cs_minus = compute_coefficients({})
    assert cs_plus == 0.0
    assert cs_minus == 0.0


def test_compute_coefficients_excludes_q_and_r():
    """Questionable and Reverse should not contribute to either coefficient."""
    counts = {
        KanoCategory.ATTRACTIVE: 5,
        KanoCategory.QUESTIONABLE: 100,
        KanoCategory.REVERSE: 100,
    }
    cs_plus, cs_minus = compute_coefficients(counts)
    # Denominator is just A = 5, so CS+ should be 1.0
    assert cs_plus == 1.0
    assert cs_minus == 0.0


def test_coefficient_quadrant_one_dimensional():
    assert coefficient_quadrant(0.8, -0.7) == "One-dimensional zone"


def test_coefficient_quadrant_attractive():
    assert coefficient_quadrant(0.8, -0.2) == "Attractive zone"


def test_coefficient_quadrant_must_be():
    assert coefficient_quadrant(0.2, -0.7) == "Must-be zone"


def test_coefficient_quadrant_indifferent():
    assert coefficient_quadrant(0.2, -0.2) == "Indifferent zone"
