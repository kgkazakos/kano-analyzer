"""Streamlit UI for kano-analyzer.

Sections:
    1. Upload survey data (long or wide CSV).
    2. Configure aggregation rule and LLM backend.
    3. View per-feature classification and coefficients.
    4. Inspect the Kano quadrant plot.
    5. Read LLM narrative for each feature (when enabled).
    6. Export results as JSON.

Launch with: kano-analyzer ui   OR   streamlit run kano_analyzer/ui.py
"""
from __future__ import annotations

import json
import os
import tempfile

import streamlit as st

from kano_analyzer.analyzer import analyze as run_analysis
from kano_analyzer.io_csv import autodetect_and_load, load_long, load_wide
from kano_analyzer.llm import (
    DEFAULT_PRIORITY,
    detect_available_backends,
    enrich_results,
    select_backend,
)
from kano_analyzer.plotting import plot_kano

st.set_page_config(
    page_title="kano-analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─── Sidebar ─────────────────────────────────────────────────────────────────
st.sidebar.title("kano-analyzer")
st.sidebar.caption(
    "Tool 26 in the CPR Orbital Series. Rule-based classification with "
    "optional LLM narrative enrichment."
)

with st.sidebar.expander("About the Kano model", expanded=False):
    st.markdown(
        """
        The Kano model classifies product features by how their presence or
        absence affects user satisfaction:

        - **Must-be** — expected baseline, dissatisfier if missing.
        - **One-dimensional** — more is better.
        - **Attractive** — unexpected delight when present.
        - **Indifferent** — doesn't move the needle.
        - **Reverse** — actively unwanted.
        - **Questionable** — contradictory responses.

        Classification uses the canonical Kano (1984) evaluation table. The
        LLM only adds interpretation, never changes the category.
        """
    )

st.sidebar.markdown("---")
st.sidebar.subheader("LLM enrichment")

available_backends = detect_available_backends()
if available_backends:
    st.sidebar.success(f"{len(available_backends)} backend(s) detected.")
    for b in available_backends:
        st.sidebar.caption(f"• {b}")
else:
    st.sidebar.warning(
        "No API keys detected. Set `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, "
        "and/or `OPENAI_API_KEY` to enable LLM enrichment."
    )

enable_llm = st.sidebar.toggle("Enable LLM narrative", value=bool(available_backends))
backend_choice = st.sidebar.selectbox(
    "Preferred backend",
    options=["auto"] + DEFAULT_PRIORITY,
    index=0,
    help="Auto picks the first available in priority order.",
)
aggregation_rule = st.sidebar.selectbox(
    "Aggregation rule",
    options=["mode", "weighted", "continuous"],
    index=0,
)


# ─── Main ────────────────────────────────────────────────────────────────────
st.title("Kano Analyzer")
st.caption(
    "Classify product features along the Kano model from a survey CSV. "
    "Probe signal, not verdict — analyst judgment still required."
)

uploaded = st.file_uploader(
    "Upload Kano survey CSV",
    type=["csv"],
    help=(
        "Long format: columns respondent_id, feature_id, functional, "
        "dysfunctional (+ optional feature_name, weight). Wide format: "
        "columns ending in _func / _dysf per feature."
    ),
)

fmt = st.radio("CSV layout", options=["auto", "long", "wide"], horizontal=True)


if uploaded:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        tmp.write(uploaded.getvalue())
        tmp_path = tmp.name

    try:
        if fmt == "long":
            pairs, names = load_long(tmp_path)
        elif fmt == "wide":
            pairs, names = load_wide(tmp_path)
        else:
            pairs, names = autodetect_and_load(tmp_path)
    except ValueError as exc:
        st.error(f"Could not parse CSV: {exc}")
        st.stop()

    st.success(
        f"Parsed {len(pairs)} response pairs across "
        f"{len({p.feature_id for p in pairs})} features."
    )

    with st.spinner("Running Kano analysis…"):
        result = run_analysis(pairs, feature_names=names, rule=aggregation_rule)

    # ─── LLM enrichment ──────────────────────────────────────────────────
    if enable_llm:
        preferred = None if backend_choice == "auto" else backend_choice
        backend = select_backend(preferred)
        if backend is None:
            st.warning(
                "LLM enrichment was requested but no backend is available. "
                "Set an API key and reload."
            )
        else:
            with st.spinner(f"Enriching with {backend}…"):
                enrich_results(result.features, backend=backend)
            st.info(f"Enriched with {backend}.")

    # ─── Summary KPIs ────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Respondents", result.n_respondents)
    col2.metric("Features", result.n_features)
    col3.metric("Bi-modal features", len(result.bimodal_features))
    col4.metric("Aggregation rule", result.aggregation_rule)

    # ─── Feature table ───────────────────────────────────────────────────
    st.subheader("Classified features")
    table_rows = [
        {
            "Feature": f.feature_name,
            "Category": f.category.label,
            "CS+": round(f.satisfaction_coefficient, 3),
            "CS-": round(f.dissatisfaction_coefficient, 3),
            "n": f.n_responses,
            "Bi-modal": "yes" if f.is_bimodal else "",
        }
        for f in result.features
    ]
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    # ─── Plot ────────────────────────────────────────────────────────────
    st.subheader("Kano quadrant plot")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_png:
        plot_path = plot_kano(result, tmp_png.name)
    if plot_path:
        st.image(plot_path, width="stretch")
        with open(plot_path, "rb") as f:
            st.download_button("Download plot (PNG)", f, file_name="kano_plot.png")
    else:
        st.info("Install matplotlib to render the quadrant plot.")

    # ─── Per-feature detail ──────────────────────────────────────────────
    st.subheader("Per-feature detail")
    for f in result.features:
        with st.expander(
            f"{f.feature_name}  —  {f.category.label}  "
            f"(CS+ {f.satisfaction_coefficient:.2f}, CS- {f.dissatisfaction_coefficient:.2f})"
        ):
            st.markdown(f"*{f.category.description}*")
            st.markdown("**Distribution of classifications**")
            st.bar_chart(f.category_distribution)
            if f.is_bimodal:
                st.warning(
                    "Bi-modal response pattern. Modal category alone may hide "
                    "the structure of disagreement — inspect the distribution."
                )
            if f.interpretation:
                st.markdown("**Interpretation**")
                st.write(f.interpretation)
            if f.strategic_recommendation:
                st.markdown("**Strategic recommendation**")
                st.write(f.strategic_recommendation)
            if f.caveats:
                st.markdown("**Caveats**")
                st.write(f.caveats)
            if f.llm_backend_used:
                st.caption(f"Generated by `{f.llm_backend_used}`")

    # ─── Export ──────────────────────────────────────────────────────────
    st.subheader("Export")
    json_bytes = json.dumps(result.to_dict(), indent=2).encode("utf-8")
    st.download_button(
        "Download results JSON",
        json_bytes,
        file_name="kano_results.json",
        mime="application/json",
    )

    # cleanup
    try:
        os.unlink(tmp_path)
    except OSError:
        pass

else:
    st.info(
        "Upload a Kano survey CSV to begin. You can generate a synthetic "
        "dataset with the CLI: `kano-analyzer generate -o synthetic.csv`."
    )
    st.markdown(
        """
        ### Expected long format

        ```csv
        respondent_id,feature_id,feature_name,functional,dysfunctional
        R001,sso,Single sign-on,expect,dislike
        R002,sso,Single sign-on,like,dislike
        ...
        ```

        Allowed response values: `like`, `expect`, `neutral`, `live_with`, `dislike`
        (case-insensitive; underscores or spaces accepted).
        """
    )
