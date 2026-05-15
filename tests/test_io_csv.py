"""Tests for CSV loading."""
from __future__ import annotations

from pathlib import Path

import pytest

from kano_analyzer.io_csv import autodetect_and_load, load_long, load_wide

FIXTURES = Path(__file__).parent / "fixtures"


def test_load_long_basic():
    pairs, names = load_long(FIXTURES / "sample_long.csv")
    assert len(pairs) == 20
    assert names["sso"] == "Single sign-on"
    assert names["dark_mode"] == "Dark mode"


def test_load_long_missing_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b,c\n1,2,3\n")
    with pytest.raises(ValueError, match="Missing required columns"):
        load_long(bad)


def test_load_wide_basic():
    pairs, names = load_wide(FIXTURES / "sample_wide.csv")
    feature_ids = {p.feature_id for p in pairs}
    assert feature_ids == {"sso", "dark_mode"}
    assert len(pairs) == 6  # 3 respondents x 2 features


def test_autodetect_long():
    pairs, _ = autodetect_and_load(FIXTURES / "sample_long.csv")
    assert len(pairs) == 20


def test_autodetect_wide():
    pairs, _ = autodetect_and_load(FIXTURES / "sample_wide.csv")
    assert len(pairs) == 6


def test_load_wide_skips_empty_cells(tmp_path):
    csv_path = tmp_path / "wide.csv"
    csv_path.write_text(
        "respondent_id,sso_func,sso_dysf\nR001,like,dislike\nR002,,\n"
    )
    pairs, _ = load_wide(csv_path)
    assert len(pairs) == 1
    assert pairs[0].respondent_id == "R001"
