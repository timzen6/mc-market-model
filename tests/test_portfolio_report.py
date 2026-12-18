"""Tests for the focused three-strategy wealth-time report."""

import re
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest

from explore.portfolio_report import build_parser
from src.portfolio.engine import StrategyMode
from src.portfolio.report import (
    DEFAULT_PORTFOLIO_CONFIG,
    DISCLAIMER,
    build_report_data,
    load_report_config,
    write_html_report,
)
from src.portfolio.report_format import frame_html
from src.portfolio.report_plots import fan_chart, fan_y_range, overlay_chart
from src.portfolio.report_tables import (
    COMPARISON_COLUMNS,
    comparison_table,
    setup_cashflows,
)

SMALL_CONFIG = """\
seed = 7
num_scenarios = 12
num_quarters = 8
start_capital = 10_000.0
eval_years = [1, 2]
kelly_gammas = [1.0, 2.0]
modes = ["buy_and_hold", "hard_rebalancing"]
strategy_weights = [
  [1.0, 0.0, 0.0],
  [0.8, 0.2, 0.0],
  [0.6, 0.4, 0.0],
]

[cashflow_cases]
lump_sum = 0.0
savings = 100.0
"""


def test_focused_report_builds_six_row_comparisons_and_fan_charts(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "portfolio.toml"
    config_path.write_text(SMALL_CONFIG)
    output_path = tmp_path / "report.html"
    config = load_report_config(config_path)
    data = build_report_data(config)

    assert len(data.strategies) == 12
    assert {run.label for run in data.strategies} == {
        "100 / 0 / 0",
        "80 / 20 / 0",
        "60 / 40 / 0",
    }
    assert all(run.wealth_path.shape == (12, 8) for run in data.strategies)
    assert all(run.summary.height == 2 for run in data.strategies)
    assert not hasattr(data, "grid")

    case_runs = [run for run in data.strategies if run.case_name == "savings"]
    comparison = comparison_table(case_runs, 2)
    assert comparison.height == 6
    assert comparison.columns == COMPARISON_COLUMNS
    assert comparison.get_column("Allocation").to_list() == [
        "100 / 0 / 0",
        "100 / 0 / 0",
        "80 / 20 / 0",
        "80 / 20 / 0",
        "60 / 40 / 0",
        "60 / 40 / 0",
    ]
    hard = comparison.filter(pl.col("Mode") == "Hard rebalancing")
    buy_and_hold = comparison.filter(pl.col("Mode") == "Buy-and-hold")
    assert hard.get_column("Inflow-only share").null_count() == 0
    assert hard.get_column("Stocks sold").null_count() == 0
    assert hard.get_column("Bonds sold").null_count() == 0
    assert buy_and_hold.get_column("Inflow-only share").null_count() == 3
    assert buy_and_hold.get_column("Stocks sold").null_count() == 3
    assert buy_and_hold.get_column("Bonds sold").null_count() == 3

    setup = setup_cashflows(config)
    assert (
        setup.filter(pl.col("Case") == "lump_sum").row(0, named=True)["Total contributed"]
        == 10_000.0
    )
    assert (
        setup.filter(pl.col("Case") == "savings").row(0, named=True)["Total contributed"]
        == 10_800.0
    )

    allocation_runs = [run for run in case_runs if run.label == "100 / 0 / 0"]
    shared_range = fan_y_range(allocation_runs)
    figures = [fan_chart(run, shared_range, run.label) for run in allocation_runs]
    for figure in figures:
        assert tuple(figure.layout.yaxis.range) == shared_range
        assert len(figure.data) == 8
        assert sum(trace.fill == "toself" for trace in figure.data) == 2
        assert any(trace.line.dash == "dash" for trace in figure.data)
        assert any(trace.line.width == 3 for trace in figure.data)
        assert sum(trace.mode == "markers+text" for trace in figure.data) == 2
    overlay = overlay_chart(case_runs, StrategyMode.HARD_REBALANCING, "Overlay")
    assert len(overlay.data) == 7
    assert overlay.layout.showlegend is True

    write_html_report(data, output_path)
    html = output_path.read_text()
    assert html.count(DISCLAIMER) == 1
    assert html.index(DISCLAIMER) < html.index("Setup") < html.index("How to read")
    assert "2 years / 8 quarters" in html
    assert "10,800" in html
    assert "100 / 0 / 0" in html
    assert "80 / 20 / 0" in html
    assert "60 / 40 / 0" in html
    assert "Buy-and-hold" in html
    assert "Hard rebalancing" in html
    assert "<details><summary>How to read this report</summary>" in html
    assert "<details><summary>Full config JSON</summary>" in html
    assert "<details><summary>Static Kelly reference" in html
    assert "<details><summary>Intermediate-year comparisons</summary>" in html
    assert "Key takeaways" not in html
    assert "Pareto" not in html
    assert "Heatmap" not in html
    assert "grid_step" not in html
    assert html.count("plotly-graph-div") == 14

    final_tables = re.findall(
        r"<h3>Final comparison — 2 years</h3>\s*"
        r"<div class='table-wrap'>(<table.*?</table>)</div>",
        html,
        re.S,
    )
    assert len(final_tables) == 2
    assert all(table.count("<tr") == 7 for table in final_tables)
    assert not output_path.with_name(output_path.name + ".tmp").exists()


def test_table_numbers_are_human_readable() -> None:
    frame = pl.DataFrame(
        {
            "Median wealth": [34972.1465, None],
            "Median max DD": [0.4059, None],
            "Median multiple": [3.5, None],
            "Stocks": [0.406, None],
            "Year": [30, None],
        }
    )
    html = frame_html(frame)
    assert "34,972" in html
    assert "40.6%" in html
    assert "3.50x" in html
    assert "<td>30</td>" in html
    assert html.count("N/A") == 5


def test_baseline_config_uses_fast_focused_scope() -> None:
    config = load_report_config(DEFAULT_PORTFOLIO_CONFIG)
    assert config.num_scenarios == 100
    assert config.num_quarters == 80
    assert config.eval_years == (10, 20)
    assert config.strategy_weights == (
        (1.0, 0.0, 0.0),
        (0.8, 0.2, 0.0),
        (0.6, 0.4, 0.0),
    )
    assert [case.name for case in config.cashflow_cases] == ["lump_sum", "savings"]
    assert not hasattr(config, "grid_step")
    setup = setup_cashflows(config)
    assert (
        setup.filter(pl.col("Case") == "savings").row(0, named=True)["Total contributed"]
        == 30_000.0
    )


def test_report_config_rejects_wrong_strategy_count_or_cash() -> None:
    config = load_report_config(DEFAULT_PORTFOLIO_CONFIG)
    with pytest.raises(ValueError, match="exactly three"):
        replace(config, strategy_weights=config.strategy_weights[:2])
    with pytest.raises(ValueError, match="must not allocate to cash"):
        replace(config, strategy_weights=((0.8, 0.1, 0.1),) + config.strategy_weights[1:])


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
