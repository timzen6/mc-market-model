"""Tests for the simplified hard-rebalancing wealth-time report."""

import re
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest

import src.portfolio.report as report_module
from explore.portfolio_report import build_parser
from src.portfolio.engine import StrategyMode
from src.portfolio.report import (
    COMPARISON_COLUMNS,
    DEFAULT_PORTFOLIO_CONFIG,
    DISCLAIMER,
    CashflowCase,
    StrategyRun,
    build_report_data,
    comparison_table,
    frame_html,
    load_report_config,
    setup_cashflows,
    write_html_report,
)
from src.portfolio.report_plots import (
    FanSeries,
    fan_chart,
    fan_series,
    fan_y_range,
    overlay_chart,
)

SMALL_CONFIG = """\
seed = 7
num_scenarios = 12
num_quarters = 8
start_capital = 10_000.0
eval_years = [1, 2]
kelly_gammas = [1.0, 2.0]
modes = ["hard_rebalancing"]
strategy_weights = [
  [1.0, 0.0, 0.0],
  [0.8, 0.2, 0.0],
  [0.6, 0.4, 0.0],
]

[cashflow_cases]
lump_sum = 0.0
savings = 100.0
"""


def test_simplified_report_builds_sorted_comparison_and_shared_fans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "portfolio.toml"
    config_path.write_text(SMALL_CONFIG)
    output_path = tmp_path / "report.html"
    config = load_report_config(config_path)
    data = build_report_data(config)

    assert len(data.strategies) == 6
    assert all(run.config.mode is StrategyMode.HARD_REBALANCING for run in data.strategies)
    assert all(run.wealth_path.shape == (12, 8) for run in data.strategies)
    assert all(run.summary.height == 2 for run in data.strategies)

    comparison = comparison_table(data.strategies, config, 2)
    assert comparison.height == 6
    assert comparison.columns == COMPARISON_COLUMNS
    assert "Mode" not in comparison.columns
    assert comparison.get_column("Case").to_list() == ["lump_sum"] * 3 + ["savings"] * 3
    assert (
        comparison.get_column("Allocation").to_list()
        == [
            "100 / 0 / 0",
            "80 / 20 / 0",
            "60 / 40 / 0",
        ]
        * 2
    )
    lump_sum = comparison.filter(pl.col("Case") == "lump_sum")
    savings = comparison.filter(pl.col("Case") == "savings")
    assert lump_sum.get_column("Inflow-only (1st half)").null_count() == 3
    assert lump_sum.get_column("Inflow-only (full)").null_count() == 3
    assert savings.get_column("Inflow-only (1st half)").null_count() == 0
    assert savings.get_column("Inflow-only (full)").null_count() == 0
    assert savings.get_column("Stocks sold").null_count() == 0
    assert savings.get_column("Bonds sold").null_count() == 0

    setup = setup_cashflows(config)
    assert (
        setup.filter(pl.col("Case") == "lump_sum").row(0, named=True)["Total contributed"]
        == 10_000.0
    )
    assert (
        setup.filter(pl.col("Case") == "savings").row(0, named=True)["Total contributed"]
        == 10_800.0
    )

    case_runs = [run for run in data.strategies if run.case_name == "savings"]
    case_series = [fan_series(run) for run in case_runs]
    shared_range = fan_y_range(case_series)
    figures = [fan_chart(item, shared_range, item.label) for item in case_series]
    assert len(figures) == 3
    for figure in figures:
        assert tuple(figure.layout.yaxis.range) == shared_range
        assert len(figure.data) == 8
        assert sum(trace.fill == "toself" for trace in figure.data) == 2
        label_traces = [trace for trace in figure.data if trace.mode == "markers+text"]
        assert len(label_traces) == 2
        assert all(trace.cliponaxis is False for trace in label_traces)
    overlay = overlay_chart(case_series, StrategyMode.HARD_REBALANCING, "Overlay")
    assert len(overlay.data) == 7
    assert overlay.layout.showlegend is True
    single_overlay = overlay_chart(case_series[:1], StrategyMode.HARD_REBALANCING, "Single")
    assert len(single_overlay.data) == 3

    calls = 0
    original_fan_series = report_module.fan_series

    def counting_fan_series(run: StrategyRun) -> FanSeries:
        nonlocal calls
        calls += 1
        return original_fan_series(run)

    monkeypatch.setattr(report_module, "fan_series", counting_fan_series)
    write_html_report(data, output_path)
    assert calls == len(data.strategies)
    html = output_path.read_text()
    assert html.count(DISCLAIMER) == 1
    assert html.index(DISCLAIMER) < html.index("Setup") < html.index("Final comparison")
    assert html.index("Final comparison") < html.index("How to read this report")
    assert "2 years / 8 quarters" in html
    assert "10,800" in html
    assert "Inflow-only (1st half)" in html
    assert "Inflow-only (full)" in html
    assert "Buy-and-hold" not in html
    assert "<details><summary>How to read this report</summary>" in html
    assert "<details><summary>Full config JSON</summary>" in html
    assert "<details><summary>Static Kelly reference" in html
    assert "<details><summary>Intermediate-year comparisons</summary>" in html
    assert "Key takeaways" not in html
    assert "Pareto" not in html
    assert "Heatmap" not in html
    assert "grid_step" not in html
    assert html.count("plotly-graph-div") == 8
    assert html.count("<table") == 4
    assert html.count("<details>") == 5

    final_tables = re.findall(
        r"<h3>Final comparison — 2 years</h3>\s*"
        r"<div class='table-wrap'>(<table.*?</table>)</div>",
        html,
        re.S,
    )
    assert len(final_tables) == 1
    assert final_tables[0].count("<tr") == 7
    intermediate_tables = re.findall(
        r"<h3>Comparison — 1 year</h3>\s*"
        r"<div class='table-wrap'>(<table.*?</table>)</div>",
        html,
        re.S,
    )
    assert len(intermediate_tables) == 1
    assert intermediate_tables[0].count("<tr") == 7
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
    escaped = frame_html(pl.DataFrame({"<b>Case</b>": ["<script>"]}))
    assert "<script>" not in escaped
    assert "&lt;script&gt;" in escaped
    assert "&lt;b&gt;Case&lt;/b&gt;" in escaped


def test_baseline_config_uses_fast_hard_rebalancing_scope() -> None:
    config = load_report_config(DEFAULT_PORTFOLIO_CONFIG)
    assert config.num_scenarios == 1000
    assert config.num_quarters == 80
    assert config.eval_years == (10, 20)
    assert config.modes == (StrategyMode.HARD_REBALANCING,)
    assert config.strategy_weights == (
        (1.0, 0.0, 0.0),
        (0.8, 0.2, 0.0),
        (0.6, 0.4, 0.0),
    )
    assert [case.name for case in config.cashflow_cases] == ["lump_sum", "savings"]
    setup = setup_cashflows(config)
    assert (
        setup.filter(pl.col("Case") == "savings").row(0, named=True)["Total contributed"]
        == 30_000.0
    )


def test_comparison_uses_min_max_for_unsorted_eval_years(tmp_path: Path) -> None:
    config_path = tmp_path / "portfolio.toml"
    config_path.write_text(SMALL_CONFIG)
    config = load_report_config(config_path)
    data = build_report_data(config)
    unsorted_config = replace(config, eval_years=(2, 1))
    table = comparison_table(data.strategies, unsorted_config, 2)
    run = next(
        run for run in data.strategies if run.case_name == "savings" and run.label == "80 / 20 / 0"
    )
    first = run.summary.filter(pl.col("eval_year") == 1).row(0, named=True)
    full = run.summary.filter(pl.col("eval_year") == 2).row(0, named=True)
    row = table.filter((pl.col("Case") == "savings") & (pl.col("Allocation") == run.label)).row(
        0, named=True
    )
    assert row["Inflow-only (1st half)"] == first["cf_rebal_sufficient_share"]
    assert row["Inflow-only (full)"] == full["cf_rebal_sufficient_share"]


def test_report_config_rejects_nonfinite_second_cashflow_case() -> None:
    config = load_report_config(DEFAULT_PORTFOLIO_CONFIG)
    cases = (config.cashflow_cases[0], CashflowCase("broken", float("nan")))
    with pytest.raises(ValueError, match="finite"):
        replace(config, cashflow_cases=cases)


def test_validation_is_nonempty_and_weight_based_not_fixed_size() -> None:
    config = load_report_config(DEFAULT_PORTFOLIO_CONFIG)
    with pytest.raises(ValueError, match="nonempty"):
        replace(config, strategy_weights=())
    with pytest.raises(ValueError, match="at least one"):
        comparison_table([], config, 2)

    flexible = replace(config, strategy_weights=((0.8, 0.1, 0.1),))
    assert flexible.strategy_weights == ((0.8, 0.1, 0.1),)
    with pytest.raises(ValueError, match="sum to 1"):
        replace(config, strategy_weights=((0.8, 0.1, 0.0),))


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
