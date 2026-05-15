"""The classic Kano evaluation table.

Maps a (functional, dysfunctional) response pair to a Kano category. This is
the textbook 5 x 5 matrix from Kano et al. (1984). It is deterministic — there
is no LLM involved in classification itself; the LLM is only used downstream
for narrative interpretation.
"""
from __future__ import annotations

from .models import KanoCategory, KanoResponse, ResponsePair

# Rows are FUNCTIONAL responses (what the customer feels when the feature is
# present). Columns are DYSFUNCTIONAL responses (what they feel when absent).
#
# Reference: Kano, N., Seraku, N., Takahashi, F. & Tsuji, S. (1984). Attractive
# Quality and Must-be Quality. Journal of the Japanese Society for Quality
# Control, 14(2), 39-48.
EVALUATION_TABLE: dict[tuple[KanoResponse, KanoResponse], KanoCategory] = {
    # Functional: LIKE
    (KanoResponse.LIKE, KanoResponse.LIKE): KanoCategory.QUESTIONABLE,
    (KanoResponse.LIKE, KanoResponse.EXPECT): KanoCategory.ATTRACTIVE,
    (KanoResponse.LIKE, KanoResponse.NEUTRAL): KanoCategory.ATTRACTIVE,
    (KanoResponse.LIKE, KanoResponse.LIVE_WITH): KanoCategory.ATTRACTIVE,
    (KanoResponse.LIKE, KanoResponse.DISLIKE): KanoCategory.ONE_DIMENSIONAL,
    # Functional: EXPECT
    (KanoResponse.EXPECT, KanoResponse.LIKE): KanoCategory.REVERSE,
    (KanoResponse.EXPECT, KanoResponse.EXPECT): KanoCategory.INDIFFERENT,
    (KanoResponse.EXPECT, KanoResponse.NEUTRAL): KanoCategory.INDIFFERENT,
    (KanoResponse.EXPECT, KanoResponse.LIVE_WITH): KanoCategory.INDIFFERENT,
    (KanoResponse.EXPECT, KanoResponse.DISLIKE): KanoCategory.MUST_BE,
    # Functional: NEUTRAL
    (KanoResponse.NEUTRAL, KanoResponse.LIKE): KanoCategory.REVERSE,
    (KanoResponse.NEUTRAL, KanoResponse.EXPECT): KanoCategory.INDIFFERENT,
    (KanoResponse.NEUTRAL, KanoResponse.NEUTRAL): KanoCategory.INDIFFERENT,
    (KanoResponse.NEUTRAL, KanoResponse.LIVE_WITH): KanoCategory.INDIFFERENT,
    (KanoResponse.NEUTRAL, KanoResponse.DISLIKE): KanoCategory.MUST_BE,
    # Functional: LIVE_WITH
    (KanoResponse.LIVE_WITH, KanoResponse.LIKE): KanoCategory.REVERSE,
    (KanoResponse.LIVE_WITH, KanoResponse.EXPECT): KanoCategory.INDIFFERENT,
    (KanoResponse.LIVE_WITH, KanoResponse.NEUTRAL): KanoCategory.INDIFFERENT,
    (KanoResponse.LIVE_WITH, KanoResponse.LIVE_WITH): KanoCategory.INDIFFERENT,
    (KanoResponse.LIVE_WITH, KanoResponse.DISLIKE): KanoCategory.MUST_BE,
    # Functional: DISLIKE
    (KanoResponse.DISLIKE, KanoResponse.LIKE): KanoCategory.REVERSE,
    (KanoResponse.DISLIKE, KanoResponse.EXPECT): KanoCategory.REVERSE,
    (KanoResponse.DISLIKE, KanoResponse.NEUTRAL): KanoCategory.REVERSE,
    (KanoResponse.DISLIKE, KanoResponse.LIVE_WITH): KanoCategory.REVERSE,
    (KanoResponse.DISLIKE, KanoResponse.DISLIKE): KanoCategory.QUESTIONABLE,
}


def classify_pair(pair: ResponsePair) -> KanoCategory:
    """Return the Kano category for a single functional/dysfunctional pair."""
    key = (pair.functional, pair.dysfunctional)
    if key not in EVALUATION_TABLE:
        raise ValueError(
            f"No evaluation rule for pair ({pair.functional}, "
            f"{pair.dysfunctional}). This should be unreachable."
        )
    return EVALUATION_TABLE[key]


def classify_pairs(pairs: list[ResponsePair]) -> list[tuple[ResponsePair, KanoCategory]]:
    """Classify a batch of response pairs. Returns (pair, category) tuples."""
    return [(p, classify_pair(p)) for p in pairs]
