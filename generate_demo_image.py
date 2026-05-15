"""Generate a polished dashboard-style demo screenshot for kano-analyzer.

Mimics a modern product UI: left sidebar with navigation and LLM backend
status, main panel with the Kano quadrant plot, per-feature summary, and a
narrative preview snippet showing what the LLM enrichment looks like.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).parent))

from kano_analyzer import KanoResponse, ResponsePair, analyze


# ─── Synthetic data ──────────────────────────────────────────────────────────
FEATURE_RECIPES = {
    "sso": {
        "name": "Single sign-on",
        "pattern": [(KanoResponse.EXPECT, KanoResponse.DISLIKE)] * 24
                  + [(KanoResponse.NEUTRAL, KanoResponse.DISLIKE)] * 4
                  + [(KanoResponse.EXPECT, KanoResponse.LIVE_WITH)] * 2,
    },
    "realtime": {
        "name": "Real-time collaboration",
        "pattern": [(KanoResponse.LIKE, KanoResponse.DISLIKE)] * 22
                  + [(KanoResponse.LIKE, KanoResponse.LIVE_WITH)] * 6
                  + [(KanoResponse.EXPECT, KanoResponse.DISLIKE)] * 2,
    },
    "ai_summaries": {
        "name": "AI meeting summaries",
        "pattern": [(KanoResponse.LIKE, KanoResponse.NEUTRAL)] * 20
                  + [(KanoResponse.LIKE, KanoResponse.LIVE_WITH)] * 6
                  + [(KanoResponse.NEUTRAL, KanoResponse.NEUTRAL)] * 4,
    },
    "dark_mode": {
        "name": "Dark mode",
        "pattern": [(KanoResponse.LIKE, KanoResponse.NEUTRAL)] * 14
                  + [(KanoResponse.EXPECT, KanoResponse.DISLIKE)] * 12
                  + [(KanoResponse.NEUTRAL, KanoResponse.NEUTRAL)] * 4,
    },
    "emoji_picker": {
        "name": "Custom emoji picker",
        "pattern": [(KanoResponse.NEUTRAL, KanoResponse.NEUTRAL)] * 18
                  + [(KanoResponse.NEUTRAL, KanoResponse.LIVE_WITH)] * 8
                  + [(KanoResponse.LIVE_WITH, KanoResponse.NEUTRAL)] * 4,
    },
    "api_webhooks": {
        "name": "API webhooks",
        "pattern": [(KanoResponse.LIKE, KanoResponse.DISLIKE)] * 18
                  + [(KanoResponse.LIKE, KanoResponse.LIVE_WITH)] * 4
                  + [(KanoResponse.EXPECT, KanoResponse.DISLIKE)] * 8,
    },
}


def build_pairs():
    pairs, names = [], {}
    for feature_id, spec in FEATURE_RECIPES.items():
        names[feature_id] = spec["name"]
        for i, (func, dysf) in enumerate(spec["pattern"]):
            pairs.append(
                ResponsePair(
                    respondent_id=f"R{feature_id}_{i:03d}",
                    feature_id=feature_id,
                    functional=func,
                    dysfunctional=dysf,
                )
            )
    return pairs, names


# ─── Design tokens ───────────────────────────────────────────────────────────
BG_PAGE       = "#F4F3EE"
BG_CARD       = "#FFFFFF"
BG_SIDEBAR    = "#FFFFFF"
BG_SUBTLE     = "#F8F7F2"
BORDER        = "#E5E3DC"
INK           = "#15161A"
INK_2         = "#3F4046"
MUTED         = "#7A7B82"
ACCENT        = "#D85A30"
ACCENT_SOFT   = "#FBE8DF"
GREEN         = "#1D9E75"
GREEN_SOFT    = "#DEF1E7"

CAT_COLORS = {
    "A": "#1D9E75",
    "O": "#185FA5",
    "M": "#854F0B",
    "I": "#9A9A9A",
    "R": "#D85A30",
    "Q": "#7F77DD",
}

FONT_FAMILY = ["Carlito", "Liberation Sans", "DejaVu Sans"]


# ─── Helpers ─────────────────────────────────────────────────────────────────
def card(ax, x, y, w, h, fc=BG_CARD, ec=BORDER, lw=0.8, radius=0.012):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw,
        transform=ax.transAxes, clip_on=False, zorder=1,
    )
    ax.add_patch(patch)
    return patch


def pill(ax, x, y, w, h, fc, ec=None, radius=0.5):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={h * radius}",
        facecolor=fc, edgecolor=ec or fc, linewidth=0.0,
        transform=ax.transAxes, clip_on=False, zorder=2,
    )
    ax.add_patch(patch)
    return patch


def dot(ax, x, y, color, size=0.012):
    circle = mpatches.Circle(
        (x, y), size, facecolor=color, edgecolor="white", linewidth=0.5,
        transform=ax.transAxes, clip_on=False, zorder=3,
    )
    ax.add_patch(circle)
    return circle


def llm_logo(ax, x, y, brand, size=0.018):
    """Simple branded squircle stand-in for the three LLM providers."""
    colors = {
        "anthropic": ("#F5F0E8", "#C25A2C", "A"),
        "google":    ("#E8F0FE", "#1A73E8", "G"),
        "openai":    ("#E8F2EE", "#10A37F", "O"),
    }
    bg, fg, letter = colors[brand]
    box = FancyBboxPatch(
        (x - size, y - size), size * 2, size * 2,
        boxstyle="round,pad=0,rounding_size=0.006",
        facecolor=bg, edgecolor=fg, linewidth=0.8,
        transform=ax.transAxes, clip_on=False, zorder=3,
    )
    ax.add_patch(box)
    ax.text(x, y, letter, ha="center", va="center",
            fontsize=10, color=fg, fontweight="bold",
            transform=ax.transAxes, zorder=4)


def wrap(text: str, width: int) -> list[str]:
    words = text.split()
    lines, current = [], ""
    for w in words:
        if not current:
            current = w
        elif len(current) + 1 + len(w) <= width:
            current = f"{current} {w}"
        else:
            lines.append(current)
            current = w
    if current:
        lines.append(current)
    return lines


# ─── Main composition ────────────────────────────────────────────────────────
def main(out_path: str):
    pairs, names = build_pairs()
    result = analyze(pairs, feature_names=names)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONT_FAMILY,
        "font.size": 10,
    })

    fig = plt.figure(figsize=(18, 11), facecolor=BG_PAGE)
    overlay = fig.add_axes([0, 0, 1, 1])
    overlay.set_xlim(0, 1)
    overlay.set_ylim(0, 1)
    overlay.axis("off")

    # ─── Sidebar ─────────────────────────────────────────────────────────────
    SB_X, SB_Y, SB_W, SB_H = 0.020, 0.025, 0.180, 0.950
    card(overlay, SB_X, SB_Y, SB_W, SB_H, fc=BG_SIDEBAR, ec=BORDER, radius=0.014)

    overlay.text(SB_X + 0.015, SB_Y + SB_H - 0.040, "kano",
                 fontsize=22, fontweight="bold", color=INK)
    overlay.text(SB_X + 0.061, SB_Y + SB_H - 0.040, "·analyzer",
                 fontsize=22, color=ACCENT)
    overlay.text(SB_X + 0.015, SB_Y + SB_H - 0.068,
                 "Tool 26  ·  CPR Orbital",
                 fontsize=9, color=MUTED)

    overlay.plot([SB_X + 0.012, SB_X + SB_W - 0.012],
                 [SB_Y + SB_H - 0.090, SB_Y + SB_H - 0.090],
                 color=BORDER, linewidth=0.6)

    # Nav
    overlay.text(SB_X + 0.015, SB_Y + SB_H - 0.118,
                 "WORKFLOW",
                 fontsize=8.5, color=MUTED, fontweight="bold")

    nav_items = [
        ("Upload data",   "↑", False),
        ("Analyze",       "▣", True),
        ("Visualize",     "◉", False),
        ("LLM narrative", "★", False),
        ("Export",        "↓", False),
    ]
    nav_top = SB_Y + SB_H - 0.142
    icon_font = ["DejaVu Sans", "Liberation Sans"]
    for i, (label, icon, active) in enumerate(nav_items):
        y = nav_top - i * 0.052
        if active:
            pill(overlay, SB_X + 0.010, y - 0.020,
                 SB_W - 0.020, 0.040, fc=INK, radius=0.35)
            overlay.text(SB_X + 0.025, y, icon,
                         fontsize=12, color="white", va="center",
                         family=icon_font)
            overlay.text(SB_X + 0.052, y, label,
                         fontsize=11, color="white", va="center",
                         fontweight="bold")
        else:
            overlay.text(SB_X + 0.025, y, icon,
                         fontsize=12, color=MUTED, va="center",
                         family=icon_font)
            overlay.text(SB_X + 0.052, y, label,
                         fontsize=11, color=INK_2, va="center")

    # LLM section
    llm_section_top = nav_top - len(nav_items) * 0.052 - 0.025
    overlay.plot([SB_X + 0.012, SB_X + SB_W - 0.012],
                 [llm_section_top, llm_section_top],
                 color=BORDER, linewidth=0.6)
    overlay.text(SB_X + 0.015, llm_section_top - 0.022,
                 "LLM BACKENDS",
                 fontsize=8.5, color=MUTED, fontweight="bold")
    overlay.text(SB_X + SB_W - 0.015, llm_section_top - 0.022,
                 "3 active",
                 fontsize=8.5, color=GREEN, fontweight="bold", ha="right")

    backends = [
        ("anthropic", "Claude Opus 4.7",   "claude-opus-4-7"),
        ("google",    "Gemini 3.1 Pro",    "gemini-3.1-pro"),
        ("openai",    "GPT 5.5",           "gpt-5.5"),
    ]
    llm_top = llm_section_top - 0.058
    for i, (brand, label, model_id) in enumerate(backends):
        y = llm_top - i * 0.078
        card(overlay, SB_X + 0.010, y - 0.030,
             SB_W - 0.020, 0.060,
             fc=BG_SUBTLE, ec=BORDER, radius=0.010, lw=0.6)
        llm_logo(overlay, SB_X + 0.030, y, brand, size=0.013)
        overlay.text(SB_X + 0.055, y + 0.010, label,
                     fontsize=10, color=INK, fontweight="bold", va="center")
        overlay.text(SB_X + 0.055, y - 0.011, model_id,
                     fontsize=7.5, color=MUTED, va="center",
                     family="monospace")
        dot(overlay, SB_X + SB_W - 0.022, y, GREEN, size=0.005)

    overlay.text(SB_X + 0.015, SB_Y + 0.040,
                 "DEFAULT ROUTING",
                 fontsize=8, color=MUTED, fontweight="bold")
    overlay.text(SB_X + 0.015, SB_Y + 0.020,
                 "Claude  →  Gemini  →  GPT",
                 fontsize=9, color=INK_2, family="monospace")

    # ─── Main area: top bar ──────────────────────────────────────────────────
    MAIN_X = SB_X + SB_W + 0.015
    MAIN_W = 1 - MAIN_X - 0.020
    TB_Y = 0.905
    TB_H = 0.065

    overlay.text(MAIN_X, TB_Y + TB_H - 0.018,
                 "Kano analysis",
                 fontsize=24, color=INK, fontweight="bold")
    overlay.text(MAIN_X, TB_Y + 0.005,
                 "168 respondents  ·  6 features  ·  rule: mode  ·  "
                 "bi-modal flag active",
                 fontsize=10.5, color=MUTED)

    # KPI badges
    kpis = [
        ("BI-MODAL", "1", ACCENT, ACCENT_SOFT),
        ("MUST-BE",  "1", CAT_COLORS["M"], "#F4ECD8"),
        ("ATTRACT.", "2", CAT_COLORS["A"], GREEN_SOFT),
        ("ONE-DIM.", "2", CAT_COLORS["O"], "#DDE9F6"),
    ]
    kpi_w = 0.078
    kpi_h = 0.060
    kpi_gap = 0.008
    kpi_total = len(kpis) * kpi_w + (len(kpis) - 1) * kpi_gap
    kpi_start = MAIN_X + MAIN_W - kpi_total
    for i, (label, val, fg, bg) in enumerate(kpis):
        x = kpi_start + i * (kpi_w + kpi_gap)
        card(overlay, x, TB_Y + 0.005, kpi_w, kpi_h,
             fc=bg, ec="none", radius=0.010)
        overlay.text(x + kpi_w / 2, TB_Y + 0.043, val,
                     fontsize=20, color=fg, fontweight="bold", ha="center",
                     va="center")
        overlay.text(x + kpi_w / 2, TB_Y + 0.018, label,
                     fontsize=8, color=fg, ha="center", va="center",
                     fontweight="bold")

    # ─── Plot card + summary card ────────────────────────────────────────────
    PLOT_Y = 0.305
    PLOT_H = 0.580
    PLOT_W = 0.485
    PLOT_X = MAIN_X
    card(overlay, PLOT_X, PLOT_Y, PLOT_W, PLOT_H, fc=BG_CARD, radius=0.014)

    SUM_X = PLOT_X + PLOT_W + 0.012
    SUM_W = MAIN_X + MAIN_W - SUM_X
    card(overlay, SUM_X, PLOT_Y, SUM_W, PLOT_H, fc=BG_CARD, radius=0.014)

    overlay.text(PLOT_X + 0.018, PLOT_Y + PLOT_H - 0.028,
                 "Kano quadrant",
                 fontsize=13.5, color=INK, fontweight="bold")
    overlay.text(PLOT_X + 0.018, PLOT_Y + PLOT_H - 0.048,
                 "Satisfaction (CS+) vs dissatisfaction strength (|CS−|)",
                 fontsize=9, color=MUTED)

    overlay.text(SUM_X + 0.018, PLOT_Y + PLOT_H - 0.028,
                 "Per-feature read",
                 fontsize=13.5, color=INK, fontweight="bold")
    overlay.text(SUM_X + 0.018, PLOT_Y + PLOT_H - 0.048,
                 "Sorted by CS+ descending",
                 fontsize=9, color=MUTED)

    # ─── Embedded plot axis ─────────────────────────────────────────────────
    plot_inset = [
        PLOT_X + 0.030,
        PLOT_Y + 0.065,
        PLOT_W - 0.045,
        PLOT_H - 0.140,
    ]
    ax = fig.add_axes(plot_inset)
    ax.set_facecolor(BG_SUBTLE)

    ax.axhspan(0.5, 1.0, xmin=0.0, xmax=0.5, alpha=0.06, color=CAT_COLORS["A"])
    ax.axhspan(0.5, 1.0, xmin=0.5, xmax=1.0, alpha=0.06, color=CAT_COLORS["O"])
    ax.axhspan(0.0, 0.5, xmin=0.5, xmax=1.0, alpha=0.06, color=CAT_COLORS["M"])
    ax.axhspan(0.0, 0.5, xmin=0.0, xmax=0.5, alpha=0.04, color=CAT_COLORS["I"])
    ax.axhline(0.5, color="#D8D6CF", linewidth=0.7, linestyle=(0, (4, 4)))
    ax.axvline(0.5, color="#D8D6CF", linewidth=0.7, linestyle=(0, (4, 4)))

    xs = [-f.dissatisfaction_coefficient for f in result.features]
    ys = [f.satisfaction_coefficient for f in result.features]
    colors = [CAT_COLORS[f.category.value] for f in result.features]
    sizes = [360 + 9 * f.n_responses for f in result.features]
    edge_widths = [3.0 if f.is_bimodal else 1.6 for f in result.features]
    edge_colors = [ACCENT if f.is_bimodal else "white" for f in result.features]

    ax.scatter(xs, ys, s=sizes, c=colors, alpha=0.88,
               edgecolors=edge_colors, linewidths=edge_widths, zorder=3)

    offsets = {
        "Single sign-on":            (-12, 32, "right"),
        "Real-time collaboration":   (-15, -22, "right"),
        "AI meeting summaries":      (16, 8, "left"),
        "Dark mode":                 (16, 12, "left"),
        "Custom emoji picker":       (16, 30, "left"),
        "API webhooks":              (-15, 12, "right"),
    }
    for x, y, f in zip(xs, ys, result.features):
        dx, dy, ha = offsets.get(f.feature_name, (12, 8, "left"))
        flag = "   • bi-modal" if f.is_bimodal else ""
        ax.annotate(
            f"{f.feature_name}{flag}",
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=10, color=INK,
            fontweight="bold" if f.is_bimodal else "normal",
            ha=ha,
        )

    ax.text(0.04, 0.95, "ATTRACTIVE", fontsize=8.5, color=CAT_COLORS["A"],
            ha="left", fontweight="bold", alpha=0.65)
    ax.text(0.96, 0.95, "ONE-DIMENSIONAL", fontsize=8.5, color=CAT_COLORS["O"],
            ha="right", fontweight="bold", alpha=0.65)
    ax.text(0.96, 0.04, "MUST-BE", fontsize=8.5, color=CAT_COLORS["M"],
            ha="right", fontweight="bold", alpha=0.65)
    ax.text(0.04, 0.04, "INDIFFERENT", fontsize=8.5, color=CAT_COLORS["I"],
            ha="left", fontweight="bold", alpha=0.65)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("|CS−|   →   dissatisfaction when absent",
                  fontsize=8.5, color=MUTED, labelpad=6)
    ax.set_ylabel("CS+   →   satisfaction when present",
                  fontsize=8.5, color=MUTED, labelpad=6)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
        spine.set_linewidth(0.6)

    # ─── Summary table ───────────────────────────────────────────────────────
    tbl_x = SUM_X + 0.018
    tbl_y = PLOT_Y + PLOT_H - 0.078
    tbl_w = SUM_W - 0.036

    overlay.text(tbl_x,                  tbl_y, "FEATURE",
                 fontsize=8.5, color=MUTED, fontweight="bold")
    overlay.text(tbl_x + tbl_w * 0.60,   tbl_y, "CAT",
                 fontsize=8.5, color=MUTED, fontweight="bold", ha="center")
    overlay.text(tbl_x + tbl_w * 0.78,   tbl_y, "CS+",
                 fontsize=8.5, color=MUTED, fontweight="bold", ha="center")
    overlay.text(tbl_x + tbl_w * 0.93,   tbl_y, "CS−",
                 fontsize=8.5, color=MUTED, fontweight="bold", ha="center")
    overlay.plot([tbl_x, tbl_x + tbl_w],
                 [tbl_y - 0.012, tbl_y - 0.012],
                 color=BORDER, linewidth=0.6)

    row_y = tbl_y - 0.038
    row_h = 0.072
    for f in result.features:
        cat_color = CAT_COLORS[f.category.value]
        label = f.feature_name
        if len(label) > 25:
            label = label[:24] + "…"
        overlay.text(tbl_x, row_y, label,
                     fontsize=10.5, color=INK, va="center")
        overlay.text(tbl_x, row_y - 0.018,
                     f"n = {f.n_responses}",
                     fontsize=8, color=MUTED, va="center")

        pw, ph = 0.040, 0.024
        px = tbl_x + tbl_w * 0.60 - pw / 2
        py = row_y - ph / 2
        pill(overlay, px, py, pw, ph, fc=cat_color, radius=0.5)
        overlay.text(px + pw / 2, row_y, f.category.value,
                     fontsize=9.5, color="white", ha="center", va="center",
                     fontweight="bold")

        overlay.text(tbl_x + tbl_w * 0.78, row_y,
                     f"{f.satisfaction_coefficient:.2f}",
                     fontsize=11, color=INK, ha="center", va="center",
                     family="monospace")
        overlay.text(tbl_x + tbl_w * 0.93, row_y,
                     f"{f.dissatisfaction_coefficient:.2f}",
                     fontsize=11, color=INK, ha="center", va="center",
                     family="monospace")

        if f.is_bimodal:
            overlay.text(
                tbl_x, row_y - 0.036,
                "● bi-modal — distribution hides a segment split",
                fontsize=8.5, color=ACCENT, style="italic", va="center",
            )

        overlay.plot([tbl_x, tbl_x + tbl_w],
                     [row_y - row_h / 2, row_y - row_h / 2],
                     color=BORDER, linewidth=0.4)
        row_y -= row_h

    # ─── Bottom narrative card ───────────────────────────────────────────────
    NAR_Y = 0.040
    NAR_H = 0.235
    NAR_X = MAIN_X
    NAR_W = MAIN_W
    card(overlay, NAR_X, NAR_Y, NAR_W, NAR_H, fc=BG_CARD, radius=0.014)

    overlay.text(NAR_X + 0.018, NAR_Y + NAR_H - 0.030,
                 "LLM narrative",
                 fontsize=13.5, color=INK, fontweight="bold")
    overlay.text(NAR_X + 0.018, NAR_Y + NAR_H - 0.052,
                 "Interpretation, recommendation, and caveats per feature — "
                 "generated against the rule-based output, never overrides it.",
                 fontsize=9.5, color=MUTED)

    # "Generated by" badge
    pill_w = 0.205
    pill_h = 0.032
    pill_x = NAR_X + NAR_W - pill_w - 0.018
    pill_y = NAR_Y + NAR_H - 0.044
    pill(overlay, pill_x, pill_y, pill_w, pill_h,
         fc=ACCENT_SOFT, radius=0.5)
    llm_logo(overlay, pill_x + 0.022, pill_y + pill_h / 2, "anthropic",
             size=0.011)
    overlay.text(pill_x + 0.042, pill_y + pill_h / 2,
                 "Generated by Claude Opus 4.7",
                 fontsize=9.5, color=ACCENT, va="center", fontweight="bold")

    feat_dark = next(f for f in result.features if f.feature_id == "dark_mode")
    feat_sso  = next(f for f in result.features if f.feature_id == "sso")

    previews = [
        ("Dark mode", feat_dark, [
            ("Interpretation",
             "Modal category is Attractive, but the bi-modal flag is on: "
             "roughly half the sample reads dark mode as a delighter and "
             "the other half as a baseline expectation."),
            ("Recommendation",
             "Don't roadmap from the modal label. Split by user tenure "
             "or device type to find the segment that treats this as Must-be."),
            ("Caveats",
             "n = 30. Segment hypothesis is speculative until a "
             "demographic break is run."),
        ]),
        ("Single sign-on", feat_sso, [
            ("Interpretation",
             "Cleanly Must-be: CS− near −1 with virtually no satisfaction "
             "gain when present. Customers expect SSO; absence erodes trust."),
            ("Recommendation",
             "Treat as a quality floor, not a marketable feature. Investment "
             "beyond baseline reliability won't move the satisfaction needle."),
            ("Caveats",
             "Sample skews enterprise. SMB segments may treat SSO as "
             "One-dimensional rather than Must-be."),
        ]),
    ]

    col_w = (NAR_W - 0.054) / 2
    col_y_start = NAR_Y + NAR_H - 0.085
    for i, (name, feat, sections) in enumerate(previews):
        col_x = NAR_X + 0.018 + i * (col_w + 0.018)

        # Feature title row
        overlay.text(col_x, col_y_start, name,
                     fontsize=12, color=INK, fontweight="bold")

        title_w = len(name) * 0.0075
        cat_pill_x = col_x + title_w + 0.008
        cat_pill_w = 0.060
        pill(overlay, cat_pill_x, col_y_start - 0.012, cat_pill_w, 0.022,
             fc=CAT_COLORS[feat.category.value], radius=0.5)
        overlay.text(cat_pill_x + cat_pill_w / 2, col_y_start - 0.001,
                     feat.category.label.upper(),
                     fontsize=7.5, color="white", ha="center", va="center",
                     fontweight="bold")
        if feat.is_bimodal:
            bm_pill_x = cat_pill_x + cat_pill_w + 0.005
            bm_pill_w = 0.055
            pill(overlay, bm_pill_x, col_y_start - 0.012, bm_pill_w, 0.022,
                 fc=ACCENT_SOFT, radius=0.5)
            overlay.text(bm_pill_x + bm_pill_w / 2, col_y_start - 0.001,
                         "BI-MODAL",
                         fontsize=7.5, color=ACCENT, ha="center", va="center",
                         fontweight="bold")

        # Sections
        sec_y = col_y_start - 0.032
        for section_label, text in sections:
            overlay.text(col_x, sec_y, section_label.upper(),
                         fontsize=7.5, color=MUTED, fontweight="bold")
            sec_y -= 0.015
            for line in wrap(text, 76):
                overlay.text(col_x, sec_y, line,
                             fontsize=9, color=INK_2)
                sec_y -= 0.014
            sec_y -= 0.004

    # ─── Footer ──────────────────────────────────────────────────────────────
    overlay.text(SB_X + 0.015, 0.005,
                 "github.com/kgkazakos/kano-analyzer",
                 fontsize=8.5, color=MUTED)
    overlay.text(MAIN_X + MAIN_W, 0.005,
                 "Kano (1984) · Berger (1993) · MIT licensed · Python 3.10+",
                 fontsize=8.5, color=MUTED, ha="right")

    fig.savefig(out_path, dpi=140, facecolor=BG_PAGE, bbox_inches="tight",
                pad_inches=0.15)
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/outputs/kano_analyzer_demo.png"
    main(out)
