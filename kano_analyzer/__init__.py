"""kano-analyzer — LLM-augmented Kano model classification and analysis.

Tool 26 in the CPR Orbital Series by Kostas Kazakos.
"""
from __future__ import annotations

__version__ = "0.1.0"

from .analyzer import analyze
from .coefficients import compute_coefficients
from .evaluation import EVALUATION_TABLE, classify_pair, classify_pairs
from .models import (
    FeatureClassification,
    KanoAnalysisResult,
    KanoCategory,
    KanoResponse,
    ResponsePair,
)

__all__ = [
    "__version__",
    "analyze",
    "classify_pair",
    "classify_pairs",
    "compute_coefficients",
    "EVALUATION_TABLE",
    "FeatureClassification",
    "KanoAnalysisResult",
    "KanoCategory",
    "KanoResponse",
    "ResponsePair",
]
