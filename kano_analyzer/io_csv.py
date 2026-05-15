"""CSV ingestion for Kano survey data.

Supports two common shapes:

1. Long format (preferred): one row per (respondent, feature) with columns:
       respondent_id, feature_id, functional, dysfunctional[, weight, feature_name]

2. Wide format: one row per respondent, two columns per feature using
   suffixes _func and _dysf, e.g.:
       respondent_id, dark_mode_func, dark_mode_dysf, sso_func, sso_dysf, ...

The wide loader infers feature ids from the column suffixes.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

from .models import KanoResponse, ResponsePair


def load_long(
    path: str | Path,
) -> tuple[list[ResponsePair], dict[str, str]]:
    """Load a long-format Kano CSV.

    Returns (pairs, feature_names) where feature_names maps feature_id ->
    human-readable name if a `feature_name` column is present.
    """
    pairs: list[ResponsePair] = []
    feature_names: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"respondent_id", "feature_id", "functional", "dysfunctional"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            missing = required - set(reader.fieldnames or [])
            raise ValueError(f"Missing required columns: {sorted(missing)}")
        for row in reader:
            weight = float(row["weight"]) if row.get("weight") else 1.0
            pair = ResponsePair(
                respondent_id=row["respondent_id"].strip(),
                feature_id=row["feature_id"].strip(),
                functional=KanoResponse.from_string(row["functional"]),
                dysfunctional=KanoResponse.from_string(row["dysfunctional"]),
                weight=weight,
            )
            pairs.append(pair)
            if row.get("feature_name") and pair.feature_id not in feature_names:
                feature_names[pair.feature_id] = row["feature_name"].strip()
    return pairs, feature_names


def load_wide(
    path: str | Path,
    func_suffix: str = "_func",
    dysf_suffix: str = "_dysf",
) -> tuple[list[ResponsePair], dict[str, str]]:
    """Load a wide-format Kano CSV where each feature has two columns.

    Column names are split on the suffix to derive the feature_id.
    """
    pairs: list[ResponsePair] = []
    feature_names: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("Empty CSV")
        feature_ids: list[str] = []
        for col in reader.fieldnames:
            if col.endswith(func_suffix):
                feat = col[: -len(func_suffix)]
                if f"{feat}{dysf_suffix}" in reader.fieldnames:
                    feature_ids.append(feat)
        if not feature_ids:
            raise ValueError(
                f"No feature columns found with suffixes {func_suffix!r}/"
                f"{dysf_suffix!r}."
            )

        for row in reader:
            respondent = row.get("respondent_id") or row.get("id") or ""
            if not respondent:
                continue
            for feat in feature_ids:
                func_raw = row.get(f"{feat}{func_suffix}", "").strip()
                dysf_raw = row.get(f"{feat}{dysf_suffix}", "").strip()
                if not func_raw or not dysf_raw:
                    continue  # skip incomplete pairs
                try:
                    pairs.append(
                        ResponsePair(
                            respondent_id=respondent.strip(),
                            feature_id=feat,
                            functional=KanoResponse.from_string(func_raw),
                            dysfunctional=KanoResponse.from_string(dysf_raw),
                        )
                    )
                except ValueError:
                    # Skip unparseable cells but continue the file
                    continue
                feature_names.setdefault(feat, feat.replace("_", " ").title())
    return pairs, feature_names


def autodetect_and_load(
    path: str | Path,
) -> tuple[list[ResponsePair], dict[str, str]]:
    """Try long format first, then fall back to wide format."""
    try:
        return load_long(path)
    except ValueError:
        return load_wide(path)


def write_results_csv(
    rows: list[dict],
    output_path: str | Path,
    fieldnames: Optional[list[str]] = None,
) -> None:
    """Write a list-of-dicts to CSV. Used by the CLI to export tabular output."""
    if not rows:
        Path(output_path).write_text("")
        return
    fieldnames = fieldnames or list(rows[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
