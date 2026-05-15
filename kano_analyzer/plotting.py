"""Kano quadrant plotting.

Generates a satisfaction (CS+) vs dissatisfaction (CS-) scatter plot with
quadrant overlays. Matplotlib is the only plotting dependency and is required
at runtime, but plot generation is optional from the CLI.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from .models import KanoAnalysisResult

logger = logging.getLogger(__name__)

# Matplotlib import is deferred to function call so import failures don't break
# the CLI for users who only need JSON output.


def plot_kano(
    result: KanoAnalysisResult,
    output_path: str | Path,
    title: Optional[str] = None,
) -> Optional[str]:
    """Render a Kano quadrant scatter plot to `output_path` (PNG).

    Returns the resolved path on success, None if matplotlib is unavailable.
    """
    try:
        import matplotlib  # noqa: F401

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        logger.warning("matplotlib unavailable: %s", exc)
        return None

    if not result.features:
        logger.warning("No features to plot.")
        return None

    fig, ax = plt.subplots(figsize=(9, 7))

    xs = [-f.dissatisfaction_coefficient for f in result.features]  # flip sign
    ys = [f.satisfaction_coefficient for f in result.features]
    names = [f.feature_name for f in result.features]
    colors_by_cat = {
        "A": "#1D9E75",
        "O": "#185FA5",
        "M": "#854F0B",
        "I": "#9A9A9A",
        "R": "#D85A30",
        "Q": "#7F77DD",
    }
    colors = [colors_by_cat.get(f.category.value, "#000000") for f in result.features]
    sizes = [60 + 6 * f.n_responses for f in result.features]

    ax.scatter(xs, ys, c=colors, s=sizes, alpha=0.75, edgecolors="white", linewidths=1.2)
    for x, y, name in zip(xs, ys, names):
        ax.annotate(
            name,
            (x, y),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
            color="#222",
        )

    # Quadrant lines (canonical thresholds at 0.5)
    ax.axhline(0.5, color="#cccccc", linewidth=0.7, linestyle="--")
    ax.axvline(0.5, color="#cccccc", linewidth=0.7, linestyle="--")

    # Quadrant labels
    ax.text(0.75, 0.95, "One-dimensional", fontsize=10, color="#185FA5", ha="center")
    ax.text(0.25, 0.95, "Attractive", fontsize=10, color="#1D9E75", ha="center")
    ax.text(0.75, 0.05, "Must-be", fontsize=10, color="#854F0B", ha="center")
    ax.text(0.25, 0.05, "Indifferent", fontsize=10, color="#9A9A9A", ha="center")

    ax.set_xlabel("Dissatisfaction strength when absent  (|CS-|)")
    ax.set_ylabel("Satisfaction gain when present  (CS+)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title or "Kano quadrant analysis")
    ax.grid(True, alpha=0.15)

    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return str(output_path)
