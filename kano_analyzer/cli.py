"""Command-line interface for kano-analyzer.

Commands:
    analyze  Run a full Kano analysis on a survey CSV.
    enrich   Add LLM narrative enrichment to an existing analysis JSON.
    generate Generate a synthetic Kano dataset for instrument testing.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.table import Table

from . import __version__
from .analyzer import analyze as run_analysis
from .io_csv import autodetect_and_load, load_long, load_wide
from .llm import DEFAULT_PRIORITY, enrich_results, select_backend
from .models import (
    FeatureClassification,
    KanoAnalysisResult,
    KanoCategory,
    KanoResponse,
)
from .plotting import plot_kano

console = Console()
logger = logging.getLogger(__name__)


def _print_results_table(result: KanoAnalysisResult) -> None:
    table = Table(title="Kano analysis", show_lines=False)
    table.add_column("Feature", style="bold")
    table.add_column("Category")
    table.add_column("CS+", justify="right")
    table.add_column("CS-", justify="right")
    table.add_column("n", justify="right")
    table.add_column("Notes")

    for f in result.features:
        notes = "bi-modal" if f.is_bimodal else ""
        cat_color = {
            "A": "green",
            "O": "blue",
            "M": "yellow",
            "I": "grey50",
            "R": "red",
            "Q": "magenta",
        }.get(f.category.value, "white")
        table.add_row(
            f.feature_name,
            f"[{cat_color}]{f.category.label}[/{cat_color}]",
            f"{f.satisfaction_coefficient:.3f}",
            f"{f.dissatisfaction_coefficient:.3f}",
            str(f.n_responses),
            notes,
        )
    console.print(table)


def _result_from_dict(data: dict) -> KanoAnalysisResult:
    """Reconstruct a KanoAnalysisResult from a previously emitted dict."""
    features = []
    for raw in data.get("features", []):
        features.append(
            FeatureClassification(
                feature_id=raw["feature_id"],
                feature_name=raw["feature_name"],
                category=KanoCategory(raw["category"]),
                category_distribution=raw.get("category_distribution", {}),
                satisfaction_coefficient=raw.get("satisfaction_coefficient", 0.0),
                dissatisfaction_coefficient=raw.get("dissatisfaction_coefficient", 0.0),
                n_responses=raw.get("n_responses", 0),
                rule=raw.get("rule", "mode"),
                is_bimodal=raw.get("is_bimodal", False),
                notes=raw.get("notes"),
                interpretation=raw.get("interpretation"),
                strategic_recommendation=raw.get("strategic_recommendation"),
                caveats=raw.get("caveats"),
                llm_backend_used=raw.get("llm_backend_used"),
            )
        )
    return KanoAnalysisResult(
        features=features,
        n_respondents=data.get("n_respondents", 0),
        n_features=data.get("n_features", len(features)),
        aggregation_rule=data.get("aggregation_rule", "mode"),
        bimodal_features=data.get("bimodal_features", []),
        metadata=data.get("metadata", {}),
    )


@click.group()
@click.version_option(__version__)
@click.option("-v", "--verbose", is_flag=True, help="Enable debug logging.")
def cli(verbose: bool) -> None:
    """kano-analyzer — LLM-augmented Kano model analysis."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )


@cli.command()
@click.argument("input_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["auto", "long", "wide"]),
    default="auto",
    help="CSV layout. 'auto' tries long then falls back to wide.",
)
@click.option(
    "--rule",
    type=click.Choice(["mode", "weighted", "continuous"]),
    default="mode",
    help="Aggregation rule.",
)
@click.option(
    "--llm/--no-llm",
    default=True,
    help="Enable LLM enrichment (default: on if API keys present).",
)
@click.option(
    "--llm-backend",
    type=click.Choice(DEFAULT_PRIORITY),
    default=None,
    help="Force a specific LLM backend. Default: first available.",
)
@click.option("--output", "-o", type=click.Path(path_type=Path), default=None)
@click.option("--plot", type=click.Path(path_type=Path), default=None, help="Save Kano plot to this PNG path.")
@click.option("--json-output", is_flag=True, help="Print JSON instead of a table.")
def analyze(
    input_path: Path,
    fmt: str,
    rule: str,
    llm: bool,
    llm_backend: Optional[str],
    output: Optional[Path],
    plot: Optional[Path],
    json_output: bool,
) -> None:
    """Run a Kano analysis on a survey CSV."""
    if fmt == "long":
        pairs, names = load_long(input_path)
    elif fmt == "wide":
        pairs, names = load_wide(input_path)
    else:
        pairs, names = autodetect_and_load(input_path)

    if not pairs:
        click.echo("No usable response pairs found.", err=True)
        sys.exit(2)

    result = run_analysis(pairs, feature_names=names, rule=rule)

    if llm:
        backend = select_backend(llm_backend)
        if backend is None:
            console.print(
                "[yellow]No LLM backend available "
                "(set ANTHROPIC_API_KEY, GEMINI_API_KEY, or OPENAI_API_KEY). "
                "Continuing with rule-based output only.[/yellow]"
            )
        else:
            console.print(f"[dim]Enriching with {backend}...[/dim]")
            enrich_results(result.features, backend=backend)

    if plot:
        path = plot_kano(result, plot)
        if path:
            console.print(f"[green]Saved plot to {path}[/green]")

    if json_output:
        data = result.to_dict()
        if output:
            output.write_text(json.dumps(data, indent=2))
        else:
            click.echo(json.dumps(data, indent=2))
        return

    _print_results_table(result)
    if output:
        output.write_text(json.dumps(result.to_dict(), indent=2))
        console.print(f"[green]Saved JSON to {output}[/green]")


@cli.command()
@click.argument("input_json", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--llm-backend",
    type=click.Choice(DEFAULT_PRIORITY),
    default=None,
)
@click.option("--output", "-o", type=click.Path(path_type=Path), default=None)
def enrich(input_json: Path, llm_backend: Optional[str], output: Optional[Path]) -> None:
    """Add LLM narrative enrichment to an existing analysis JSON."""
    data = json.loads(input_json.read_text())
    result = _result_from_dict(data)
    backend = select_backend(llm_backend)
    if backend is None:
        click.echo("No LLM backend available.", err=True)
        sys.exit(2)
    enrich_results(result.features, backend=backend)
    out = output or input_json
    out.write_text(json.dumps(result.to_dict(), indent=2))
    console.print(f"[green]Wrote enriched JSON to {out}[/green]")


@cli.command()
@click.option("--n-respondents", default=50, show_default=True, type=int)
@click.option("--n-features", default=6, show_default=True, type=int)
@click.option("--seed", default=42, show_default=True, type=int)
@click.option("--output", "-o", type=click.Path(path_type=Path), required=True)
def generate(n_respondents: int, n_features: int, seed: int, output: Path) -> None:
    """Generate a synthetic Kano dataset for testing the pipeline end-to-end.

    This produces a long-format CSV with `feature_X` ids. It is intentionally
    naive — useful for smoke tests, never for substantive analysis.
    """
    import random

    rng = random.Random(seed)
    # Each feature gets a "true" category to make synthetic outputs plausible.
    archetypes = [
        ("must_be", (KanoResponse.EXPECT, KanoResponse.DISLIKE)),
        ("performance", (KanoResponse.LIKE, KanoResponse.DISLIKE)),
        ("attractive", (KanoResponse.LIKE, KanoResponse.NEUTRAL)),
        ("indifferent", (KanoResponse.NEUTRAL, KanoResponse.NEUTRAL)),
    ]
    feature_archetypes = [archetypes[i % len(archetypes)] for i in range(n_features)]
    feature_names = [f"feature_{i+1}_{a[0]}" for i, a in enumerate(feature_archetypes)]

    noise_pool = list(KanoResponse)
    with open(output, "w", encoding="utf-8") as f:
        f.write("respondent_id,feature_id,feature_name,functional,dysfunctional\n")
        for r in range(n_respondents):
            for fi, (_, (func_default, dysf_default)) in enumerate(feature_archetypes):
                # 70% follow archetype, 30% noisy
                if rng.random() < 0.7:
                    func, dysf = func_default, dysf_default
                else:
                    func = rng.choice(noise_pool)
                    dysf = rng.choice(noise_pool)
                f.write(
                    f"R{r+1:03d},feat_{fi+1},{feature_names[fi]},"
                    f"{func.value},{dysf.value}\n"
                )
    console.print(f"[green]Wrote synthetic dataset to {output}[/green]")


@cli.command()
def ui() -> None:
    """Launch the Streamlit UI."""
    import subprocess

    from . import ui as _ui_module

    ui_path = Path(_ui_module.__file__)
    console.print(f"[dim]Launching Streamlit from {ui_path}...[/dim]")
    subprocess.run(["streamlit", "run", str(ui_path)], check=False)


if __name__ == "__main__":  # pragma: no cover
    cli()
