"""Small end-to-end checks for the reproducible portfolio HTML report."""

from pathlib import Path

import polars as pl

from explore.portfolio_report import build_parser
from src.portfolio.report import (
    DISCLAIMER,
    build_report_data,
    load_report_config,
    write_html_report,
)

SMALL_CONFIG = """\
seed = 7
num_scenarios = 12
num_quarters = 8
start_capital = 1_000.0
eval_years = [1, 2]
grid_step = 0.5
kelly_gammas = [1.0, 2.0]
modes = ["hard_rebalancing"]
reference_weights = [0.5, 0.3, 0.2]

[cashflow_cases]
savings = 100.0
withdrawal = -100.0
"""


def test_small_report_builds_all_panels_and_writes_atomically(tmp_path: Path) -> None:
    config_path = tmp_path / "portfolio.toml"
    config_path.write_text(SMALL_CONFIG)
    output_path = tmp_path / "report.html"
    config = load_report_config(config_path)

    data = build_report_data(config)

    assert data.market.returns.shape == (12, 8, 3)
    assert data.grid.height == 24
    assert data.grid.filter(pl.col("eval_year") == 2).height == 12
    assert len(data.reference_runs) == 2
    assert len(data.kelly_runs) == 4
    assert all(run.scenario_metrics is not None for run in data.reference_runs)
    assert all(run.trace_audit is not None for run in data.reference_runs)
    assert all(run.scenario_metrics is None for run in data.kelly_runs)
    assert all(run.trace_audit is None for run in data.kelly_runs)
    assert all(min(allocation.weights) >= 0.0 for allocation in data.kelly)

    write_html_report(data, output_path)

    html = output_path.read_text()
    assert "Portfolio Engine V1" in html
    assert html.count(DISCLAIMER) == 1
    assert "How to read this report" in html
    assert "Reference portfolio scorecard" in html
    assert "Static Kelly/Merton baseline" in html
    assert "Cash-flow case: savings" in html
    assert "Cash-flow case: withdrawal" in html
    assert "Deposits can mask losses" in html
    assert "Multiples are N/A" in html
    assert "Reference details — full percentiles and post-trade audit" in html
    assert "Kelly outcomes in this scenario" in html
    assert "Pareto front" in html
    assert "raw post-cash-flow wealth" in html
    assert "gamma_1" in html
    assert "N/A" in html
    assert "Run &amp; market configuration" in html
    assert html.count("<details>") == 12
    assert not output_path.with_name(output_path.name + ".tmp").exists()


def test_cli_parser_accepts_config_and_output_paths(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    market = tmp_path / "market.toml"
    output = tmp_path / "report.html"
    args = build_parser().parse_args(
        [
            "--config",
            str(config),
            "--market-config",
            str(market),
            "--output",
            str(output),
        ]
    )
    assert args.config == config
    assert args.market_config == market
    assert args.output == output
