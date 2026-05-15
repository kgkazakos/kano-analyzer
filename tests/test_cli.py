"""Tests for the kano-analyzer CLI."""
from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from kano_analyzer.cli import cli

FIXTURES = Path(__file__).parent / "fixtures"


def test_cli_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "analyze" in result.output
    assert "generate" in result.output
    assert "enrich" in result.output


def test_cli_version():
    runner = CliRunner()
    result = runner.invoke(cli, ["--version"])
    assert result.exit_code == 0


def test_cli_analyze_table_output(monkeypatch):
    # Disable LLM by clearing API keys
    for key in ["ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"]:
        monkeypatch.delenv(key, raising=False)
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["analyze", str(FIXTURES / "sample_long.csv"), "--no-llm"],
    )
    assert result.exit_code == 0
    assert "Single sign-on" in result.output


def test_cli_analyze_json_output(monkeypatch, tmp_path):
    for key in ["ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"]:
        monkeypatch.delenv(key, raising=False)
    output_path = tmp_path / "results.json"
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "analyze",
            str(FIXTURES / "sample_long.csv"),
            "--no-llm",
            "--json-output",
            "--output",
            str(output_path),
        ],
    )
    assert result.exit_code == 0
    data = json.loads(output_path.read_text())
    assert data["n_features"] == 4
    assert all(f["interpretation"] is None for f in data["features"])


def test_cli_generate_creates_csv(tmp_path):
    out = tmp_path / "synthetic.csv"
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["generate", "-o", str(out), "--n-respondents", "10", "--n-features", "4"],
    )
    assert result.exit_code == 0
    assert out.exists()
    lines = out.read_text().splitlines()
    # header + 10 respondents * 4 features
    assert len(lines) == 1 + 10 * 4


def test_cli_enrich_requires_backend(monkeypatch, tmp_path):
    for key in ["ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"]:
        monkeypatch.delenv(key, raising=False)
    # Create a minimal valid JSON
    data = {
        "n_respondents": 5,
        "n_features": 1,
        "aggregation_rule": "mode",
        "features": [
            {
                "feature_id": "sso",
                "feature_name": "SSO",
                "category": "M",
                "satisfaction_coefficient": 0.1,
                "dissatisfaction_coefficient": -0.8,
                "n_responses": 5,
            }
        ],
    }
    p = tmp_path / "results.json"
    p.write_text(json.dumps(data))
    runner = CliRunner()
    result = runner.invoke(cli, ["enrich", str(p)])
    assert result.exit_code == 2
