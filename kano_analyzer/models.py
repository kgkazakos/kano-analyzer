"""Core data models for the Kano analyzer.

Defines the response scale, Kano categories, and the dataclasses used throughout
the pipeline. Aggregation is intentionally simple — these are probe signals for
analyst judgment, not authoritative verdicts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class KanoResponse(str, Enum):
    """The five canonical answer options for Kano functional / dysfunctional
    question pairs.
    """

    LIKE = "like"
    EXPECT = "expect"
    NEUTRAL = "neutral"
    LIVE_WITH = "live_with"
    DISLIKE = "dislike"

    @classmethod
    def from_string(cls, value: str) -> "KanoResponse":
        """Parse a raw survey value into a canonical KanoResponse.

        Accepts several common variants (case-insensitive, spaces or hyphens
        interchangeable). Raises ValueError on unknown input.
        """
        if value is None:
            raise ValueError("Kano response cannot be None")
        normalized = str(value).strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "like": cls.LIKE,
            "i_like_it": cls.LIKE,
            "i_like_it_that_way": cls.LIKE,
            "expect": cls.EXPECT,
            "i_expect_it": cls.EXPECT,
            "must_be": cls.EXPECT,
            "must": cls.EXPECT,
            "neutral": cls.NEUTRAL,
            "i_am_neutral": cls.NEUTRAL,
            "no_feeling": cls.NEUTRAL,
            "live_with": cls.LIVE_WITH,
            "can_live_with": cls.LIVE_WITH,
            "i_can_live_with_it": cls.LIVE_WITH,
            "tolerate": cls.LIVE_WITH,
            "dislike": cls.DISLIKE,
            "i_dislike_it": cls.DISLIKE,
            "i_dislike_it_that_way": cls.DISLIKE,
        }
        if normalized not in aliases:
            raise ValueError(
                f"Unknown Kano response: {value!r}. Expected one of: "
                "like, expect, neutral, live_with, dislike (or common aliases)."
            )
        return aliases[normalized]


class KanoCategory(str, Enum):
    """The six categories emitted by the classic Kano evaluation table."""

    ATTRACTIVE = "A"  # Excitement / delighter
    ONE_DIMENSIONAL = "O"  # Performance
    MUST_BE = "M"  # Basic
    INDIFFERENT = "I"
    REVERSE = "R"
    QUESTIONABLE = "Q"

    @property
    def label(self) -> str:
        labels = {
            "A": "Attractive",
            "O": "One-dimensional",
            "M": "Must-be",
            "I": "Indifferent",
            "R": "Reverse",
            "Q": "Questionable",
        }
        return labels[self.value]

    @property
    def description(self) -> str:
        descriptions = {
            "A": "Unexpected delight when present; no dissatisfaction when absent.",
            "O": "Satisfaction scales linearly with implementation quality.",
            "M": "Expected baseline; absence causes strong dissatisfaction.",
            "I": "Presence or absence has little effect on satisfaction.",
            "R": "Customers actively dislike this feature being present.",
            "Q": "Contradictory responses — re-examine the question or respondent.",
        }
        return descriptions[self.value]


@dataclass
class ResponsePair:
    """A single respondent's functional / dysfunctional answer pair for one
    feature.
    """

    respondent_id: str
    feature_id: str
    functional: KanoResponse
    dysfunctional: KanoResponse
    weight: float = 1.0  # for self-stated importance weighting

    def __post_init__(self) -> None:
        if not isinstance(self.functional, KanoResponse):
            self.functional = KanoResponse.from_string(self.functional)
        if not isinstance(self.dysfunctional, KanoResponse):
            self.dysfunctional = KanoResponse.from_string(self.dysfunctional)
        if self.weight <= 0:
            raise ValueError("weight must be positive")


@dataclass
class FeatureClassification:
    """Aggregated classification result for one feature across all respondents.

    `category` is the modal Kano category. `category_distribution` exposes the
    full breakdown so analysts can spot bi-modal patterns (e.g. 40 % Must-be /
    40 % Attractive), which a single modal label would hide.
    """

    feature_id: str
    feature_name: str
    category: KanoCategory
    category_distribution: dict[str, float]
    satisfaction_coefficient: float  # CS+, in [0, 1]
    dissatisfaction_coefficient: float  # CS-, in [-1, 0]
    n_responses: int
    rule: str = "mode"  # aggregation rule used (mode | weighted | continuous)
    is_bimodal: bool = False  # flag when top two categories are within 0.10
    notes: Optional[str] = None

    # Optional LLM-enriched fields. Always JSON-serializable; default None when
    # LLM enrichment is disabled or unavailable.
    interpretation: Optional[str] = None
    strategic_recommendation: Optional[str] = None
    caveats: Optional[str] = None
    llm_backend_used: Optional[str] = None


@dataclass
class KanoAnalysisResult:
    """Full output of a Kano analysis run."""

    features: list[FeatureClassification]
    n_respondents: int
    n_features: int
    aggregation_rule: str
    bimodal_features: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "n_respondents": self.n_respondents,
            "n_features": self.n_features,
            "aggregation_rule": self.aggregation_rule,
            "bimodal_features": self.bimodal_features,
            "features": [
                {
                    "feature_id": f.feature_id,
                    "feature_name": f.feature_name,
                    "category": f.category.value,
                    "category_label": f.category.label,
                    "category_distribution": f.category_distribution,
                    "satisfaction_coefficient": f.satisfaction_coefficient,
                    "dissatisfaction_coefficient": f.dissatisfaction_coefficient,
                    "n_responses": f.n_responses,
                    "is_bimodal": f.is_bimodal,
                    "rule": f.rule,
                    "notes": f.notes,
                    "interpretation": f.interpretation,
                    "strategic_recommendation": f.strategic_recommendation,
                    "caveats": f.caveats,
                    "llm_backend_used": f.llm_backend_used,
                }
                for f in self.features
            ],
            "metadata": self.metadata,
        }
