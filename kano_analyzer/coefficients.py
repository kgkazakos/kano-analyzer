"""Customer satisfaction coefficients (Berger et al., 1993).

For a given feature, we compute:
    CS+ = (A + O) / (A + O + M + I)
    CS- = -(O + M) / (A + O + M + I)

Where A, O, M, I are the counts of Attractive, One-dimensional, Must-be, and
Indifferent classifications across respondents. Q (Questionable) and R
(Reverse) responses are excluded from the denominator because they signal
either bad data or a feature the customer does not want.

CS+ ranges over [0, 1] (higher = adding the feature increases satisfaction).
CS- ranges over [-1, 0] (more negative = absence causes dissatisfaction).
"""
from __future__ import annotations

from .models import KanoCategory


def compute_coefficients(category_counts: dict[KanoCategory, float]) -> tuple[float, float]:
    """Compute (CS+, CS-) from a dict of category -> count (or weight sum).

    Both coefficients are 0.0 if the denominator is empty (e.g. all responses
    fell into Q or R). Callers should treat that as a signal to surface a
    warning rather than to interpret the feature confidently.
    """
    a = category_counts.get(KanoCategory.ATTRACTIVE, 0.0)
    o = category_counts.get(KanoCategory.ONE_DIMENSIONAL, 0.0)
    m = category_counts.get(KanoCategory.MUST_BE, 0.0)
    i = category_counts.get(KanoCategory.INDIFFERENT, 0.0)

    denom = a + o + m + i
    if denom <= 0:
        return 0.0, 0.0

    cs_plus = (a + o) / denom
    cs_minus = -(o + m) / denom
    return cs_plus, cs_minus


def coefficient_quadrant(cs_plus: float, cs_minus: float) -> str:
    """Map (CS+, CS-) onto a human-readable quadrant for plotting and
    narrative output.

    The classic Kano quadrant interpretation uses 0.5 / -0.5 as boundaries,
    but practitioners often vary this. We keep the canonical thresholds and
    document the choice so readers can recalibrate if needed.
    """
    high_plus = cs_plus >= 0.5
    high_minus = cs_minus <= -0.5  # remember cs_minus is negative
    if high_plus and high_minus:
        return "One-dimensional zone"
    if high_plus and not high_minus:
        return "Attractive zone"
    if not high_plus and high_minus:
        return "Must-be zone"
    return "Indifferent zone"
