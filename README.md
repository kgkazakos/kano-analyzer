# kano-analyzer

**LLM-augmented Kano model analysis for product research.** Classify product features along the Kano model from survey data, with optional narrative interpretation from Claude Opus, Gemini 3.1 Pro, or GPT 5.5.

Tool 26 in the [CPR Orbital Series](https://github.com/kgkazakos).

[![CI](https://github.com/kgkazakos/kano-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/kgkazakos/kano-analyzer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

---

## What this is and what it is not

`kano-analyzer` is a deterministic, rule-based implementation of the Kano model — the classification itself never depends on an LLM. The optional LLM layer adds narrative interpretation, strategic framing, and explicit caveats once the rule-based work is done.

It is a **probe signal** for analyst judgment, not a verdict. A "must-be" label from a 30-person convenience sample does not mean the feature must ship. Bimodal distributions are flagged so you can spot disagreement that a single modal category would hide.

It is not a survey platform. Bring your own data — long or wide format CSV.

## Features

- **Canonical Kano evaluation table** (Kano et al., 1984) — exhaustively unit tested for all 25 functional × dysfunctional combinations.
- **Berger CS+ / CS- coefficients** (Berger et al., 1993) for satisfaction and dissatisfaction strength.
- **Bimodal detection** — flags features where the top two categories are within 10 percentage points, so disagreement does not disappear into a single modal label.
- **Three LLM backends, on by default** — `anthropic/claude-opus-4-7`, `gemini/gemini-3.1-pro`, `openai/gpt-5.5`. Auto-detected from environment; gracefully falls back to rule-based output if no API key is set.
- **Streamlit UI** for end-to-end exploration: upload, classify, plot, read narrative, export JSON.
- **CLI for CI integration** — `analyze`, `enrich`, `generate`, `ui`.
- **Long or wide CSV** input with autodetect.
- **MIT licensed**, fully offline-capable.

## Install

```bash
pip install kano-analyzer
```

Or from source:

```bash
git clone https://github.com/kgkazakos/kano-analyzer.git
cd kano-analyzer
pip install -e .
```

## Quickstart

### CLI

```bash
# Generate a synthetic dataset to smoke-test the pipeline
kano-analyzer generate -o synthetic.csv --n-respondents 50 --n-features 6

# Run a full analysis (LLM enrichment runs automatically if API keys are set)
kano-analyzer analyze synthetic.csv --plot kano.png --output results.json

# Force a specific backend
kano-analyzer analyze synthetic.csv --llm-backend anthropic/claude-opus-4-7

# Disable LLM entirely
kano-analyzer analyze synthetic.csv --no-llm
```

### Streamlit UI

```bash
kano-analyzer ui
# or
streamlit run kano_analyzer/ui.py
```

### Python

```python
from kano_analyzer import KanoResponse, ResponsePair, analyze

pairs = [
    ResponsePair("R001", "sso", KanoResponse.EXPECT, KanoResponse.DISLIKE),
    ResponsePair("R002", "sso", KanoResponse.EXPECT, KanoResponse.DISLIKE),
    ResponsePair("R001", "dark_mode", KanoResponse.LIKE, KanoResponse.NEUTRAL),
    ResponsePair("R002", "dark_mode", KanoResponse.LIKE, KanoResponse.NEUTRAL),
]
result = analyze(pairs)
for feature in result.features:
    print(feature.feature_id, feature.category.label, feature.satisfaction_coefficient)
```

## Input format

### Long format (preferred)

```csv
respondent_id,feature_id,feature_name,functional,dysfunctional
R001,sso,Single sign-on,expect,dislike
R002,sso,Single sign-on,like,dislike
R001,dark_mode,Dark mode,like,neutral
```

Optional `weight` column enables `--rule weighted` aggregation.

### Wide format

One row per respondent; two columns per feature using `_func` / `_dysf` suffixes:

```csv
respondent_id,sso_func,sso_dysf,dark_mode_func,dark_mode_dysf
R001,expect,dislike,like,neutral
```

### Response values

Accepted (case-insensitive, spaces or underscores): `like`, `expect`, `must_be`, `neutral`, `live_with`, `dislike`, plus the common longhand variants like `I like it`, `I can live with it`, etc.

## LLM enrichment

LLM enrichment is **on by default**. The classification itself is unaffected — the LLM only fills three optional fields on each feature:

- `interpretation` — 2–3 sentence read of what the category and coefficients mean for this specific feature.
- `strategic_recommendation` — one concrete action a product team could take.
- `caveats` — honest limits (sample size, bimodality, instrument drift) that would change the read.

When no API key is detected, those fields stay `null` and the rest of the output is identical. The JSON schema is stable across the LLM-on and LLM-off cases — safe for CI pipelines.

### Backend priority

When multiple keys are present, the first available in this order wins:

1. `ANTHROPIC_API_KEY` → `anthropic/claude-opus-4-7`
2. `GEMINI_API_KEY` → `gemini/gemini-3.1-pro`
3. `OPENAI_API_KEY` → `openai/gpt-5.5`

Override with `--llm-backend` (CLI) or the sidebar selector (UI).

## CLI reference

```text
kano-analyzer analyze INPUT [--format auto|long|wide]
                             [--rule mode|weighted|continuous]
                             [--llm/--no-llm]
                             [--llm-backend BACKEND]
                             [--plot PATH]
                             [--output PATH]
                             [--json-output]

kano-analyzer enrich   RESULTS_JSON [--llm-backend BACKEND] [--output PATH]

kano-analyzer generate -o PATH [--n-respondents N] [--n-features N] [--seed N]

kano-analyzer ui
```

## Output schema

```json
{
  "n_respondents": 50,
  "n_features": 6,
  "aggregation_rule": "mode",
  "bimodal_features": ["feat_3"],
  "features": [
    {
      "feature_id": "sso",
      "feature_name": "Single sign-on",
      "category": "M",
      "category_label": "Must-be",
      "category_distribution": {"M": 0.78, "I": 0.18, "Q": 0.04},
      "satisfaction_coefficient": 0.18,
      "dissatisfaction_coefficient": -0.78,
      "n_responses": 50,
      "is_bimodal": false,
      "rule": "mode",
      "interpretation": "...",
      "strategic_recommendation": "...",
      "caveats": "...",
      "llm_backend_used": "anthropic/claude-opus-4-7"
    }
  ]
}
```

## What kano-analyzer is careful about

**False precision.** Reporting `CS+ = 0.823` to three decimals from a 40-person sample implies reliability that does not exist. Treat the coefficients as ordinal at small n.

**The modal trap.** A feature classified as "Indifferent" might in fact be 40 % Must-be and 40 % Attractive across different segments. The bi-modal flag exists to catch this; never report the modal category in isolation.

**Wording effects.** Kano answers are highly sensitive to how the functional and dysfunctional questions are phrased. The tool can flag a Questionable rate above 10 % per feature but cannot fix a bad instrument. Run `guide-scorer` upstream if you need an instrument review.

**LLM narrative is not classification.** The category and coefficients come from the deterministic table. The LLM only interprets — and it can be wrong about the interpretation. The `caveats` field is a feature, not boilerplate.

## Part of the CPR Ecosystem

`kano-analyzer` is Tool 26 in the [CPR Orbital Series](https://github.com/kgkazakos) — 40 open-source tools building computational product research infrastructure, shipping at an almost daily cadence through December 2026.

Closest siblings in the series:

- **[max-diff-analyzer](https://github.com/kgkazakos/max-diff-analyzer)** — MaxDiff feature prioritisation (S5, Tool 25).
- **[survey-cleaner](https://github.com/kgkazakos/survey-cleaner)** — Pre-process the survey before it gets here.
- **[guide-scorer](https://github.com/kgkazakos/guide-scorer)** — Validate the instrument design before fielding.
- **[stat-narrator](https://github.com/kgkazakos/stat-narrator)** — Same LLM-narrative pattern for general statistical output.
- **[effect-sizer](https://github.com/kgkazakos/effect-sizer)** — Effect size calculation with plain-language rationale.

## Citation

If `kano-analyzer` was useful in academic work, please cite the underlying methods:

- Kano, N., Seraku, N., Takahashi, F. & Tsuji, S. (1984). *Attractive Quality and Must-be Quality.* Journal of the Japanese Society for Quality Control, 14(2), 39–48.
- Berger, C. et al. (1993). *Kano's methods for understanding customer-defined quality.* Center for Quality Management Journal, 2(4), 3–35.

## License

MIT — see [LICENSE](LICENSE).
