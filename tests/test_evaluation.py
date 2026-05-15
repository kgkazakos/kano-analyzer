"""Tests for the Kano evaluation table."""
from __future__ import annotations

import pytest

from kano_analyzer.evaluation import EVALUATION_TABLE, classify_pair, classify_pairs
from kano_analyzer.models import KanoCategory, KanoResponse, ResponsePair


def test_evaluation_table_is_complete():
    """Every (functional, dysfunctional) combination must have a mapping."""
    assert len(EVALUATION_TABLE) == 25
    for func in KanoResponse:
        for dysf in KanoResponse:
            assert (func, dysf) in EVALUATION_TABLE


def test_must_be_classification():
    pair = ResponsePair("R1", "F1", KanoResponse.EXPECT, KanoResponse.DISLIKE)
    assert classify_pair(pair) == KanoCategory.MUST_BE


def test_attractive_classification():
    pair = ResponsePair("R1", "F1", KanoResponse.LIKE, KanoResponse.NEUTRAL)
    assert classify_pair(pair) == KanoCategory.ATTRACTIVE


def test_one_dimensional_classification():
    pair = ResponsePair("R1", "F1", KanoResponse.LIKE, KanoResponse.DISLIKE)
    assert classify_pair(pair) == KanoCategory.ONE_DIMENSIONAL


def test_indifferent_classification():
    pair = ResponsePair("R1", "F1", KanoResponse.NEUTRAL, KanoResponse.NEUTRAL)
    assert classify_pair(pair) == KanoCategory.INDIFFERENT


def test_questionable_classification():
    pair = ResponsePair("R1", "F1", KanoResponse.LIKE, KanoResponse.LIKE)
    assert classify_pair(pair) == KanoCategory.QUESTIONABLE


def test_reverse_classification():
    pair = ResponsePair("R1", "F1", KanoResponse.DISLIKE, KanoResponse.LIKE)
    assert classify_pair(pair) == KanoCategory.REVERSE


def test_classify_pairs_batch():
    pairs = [
        ResponsePair("R1", "F1", KanoResponse.EXPECT, KanoResponse.DISLIKE),
        ResponsePair("R2", "F1", KanoResponse.LIKE, KanoResponse.NEUTRAL),
    ]
    results = classify_pairs(pairs)
    assert len(results) == 2
    assert results[0][1] == KanoCategory.MUST_BE
    assert results[1][1] == KanoCategory.ATTRACTIVE


def test_response_aliases():
    """from_string should accept common variants."""
    assert KanoResponse.from_string("Like") == KanoResponse.LIKE
    assert KanoResponse.from_string("I like it") == KanoResponse.LIKE
    assert KanoResponse.from_string("must-be") == KanoResponse.EXPECT
    assert KanoResponse.from_string("can_live_with") == KanoResponse.LIVE_WITH


def test_invalid_response_raises():
    with pytest.raises(ValueError):
        KanoResponse.from_string("maybe")


def test_response_pair_validates_weight():
    with pytest.raises(ValueError):
        ResponsePair("R1", "F1", KanoResponse.LIKE, KanoResponse.DISLIKE, weight=0.0)
