"""End-to-end checks for the compact, formatted portfolio HTML report."""

import re
from pathlib import Path

import polars as pl

from explore.portfolio_report import build_parser
from src.portfolio.report import (
    DEFAULT_PORTFOLIO_CONFIG,
    DISCLAIMER,
    build_report_data,
    load_report_config,
    write_html_report,
)
from src.portfolio.report_format import frame_html
from src.portfolio.report_plots import heatmap, pareto_figure
from src.portfolio.report_tables import grid_panel

SMALL_CONFIG = """\
seed = 7
num_scenarios = 12
num_quarters = 8
start_capital = 10_000.0
eval_years = [1, 2]
grid_step = 0.5
kelly_gammas = [1.0, 2.0]
modes = ["buy_and_hold", "hard_rebalancing"]
reference_weights = [0.5, 0.3, 0.2]

[cashflow_cases]
savings = 100.0
withdrawal = -100.0
"""


def test_small_report_builds_compact_final_year_layout(tmp_path: Path) -> None:
    config_path = tmp_path / "portfolio.toml"
    config_path.write_text(SMALL_CONFIG)
    output_path = tmp_path / "report.html"
    config = load_report_config(config_path)

    data = build_report_data(config)

    assert data.market.returns.shape == (12, 8, 3)
    assert data.grid.height == 48
    assert data.grid.filter(pl.col("eval_year") == 2).height == 24
    assert len(data.reference_runs) == 4
    assert len(data.kelly_runs) == 8
    assert all(run.scenario_metrics is not None for run in data.reference_runs)
    assert all(run.trace_audit is not None for run in data.reference_runs)
    assert all(run.scenario_metrics is None for run in data.kelly_runs)
    assert all(run.trace_audit is None for run in data.kelly_runs)
    withdrawal = next(run for run in data.reference_runs if run.case_name == "withdrawal")
    assert withdrawal.summary.get_column("median_twr_cagr").null_count() == 2

    panel = grid_panel(data, config.cashflow_cases[0], config.modes[0], 2)
    heatmap_figure = heatmap(panel, "max_drawdown_q90", "Risk", data.kelly)
    assert heatmap_figure.layout.height == 480
    assert heatmap_figure.layout.margin.t == 95
    assert heatmap_figure.layout.template.layout.paper_bgcolor == "white"
    pareto = pareto_figure(panel, [], 2, "Pareto", y_column="median_multiple")
    assert pareto.layout.yaxis.ticksuffix == "x"
    assert pareto.layout.xaxis.tickformat == ".0%"

    write_html_report(data, output_path)
    html = output_path.read_text()

    assert "Portfolio Engine V1" in html
    assert html.count(DISCLAIMER) == 1
    assert "Key takeaways — 2 years" in html
    assert "Highest median (q90 DD ≤ 50%)" in html
    assert "Reference scorecard — 2 years" in html
    assert "Static Kelly/Merton baseline" in html
    assert "Cash-flow case: savings" in html
    assert "Cash-flow case: withdrawal" in html
    assert "Deposits can mask losses" in html
    assert "Multiples are N/A" in html
    assert "Detailed distributions, full metrics & audit (all years)" in html
    assert "Kelly outcomes in this cash-flow case" in html
    assert "Intermediate years — allocation grid & Pareto" in html
    assert "Pareto front" in html
    assert "Top left = better" in html
    assert "raw post-cash-flow wealth" in html
    assert "gamma_1" in html
    assert "N/A" in html
    assert "<details><summary>How to read this report</summary>" in html
    assert "<details><summary>Run &amp; market configuration</summary>" in html
    assert html.count("<details>") == 15
    assert html.count("<table") == 11
    assert html.count("plotly-graph-div") == 43

    takeaways_match = re.search(
        r"<h3>Best grid allocations[^<]*</h3>\s*<div class='table-wrap'>(<table.*?</table>)",
        html,
        re.S,
    )
    assert takeaways_match is not None
    assert takeaways_match.group(1).count("<tr") == 7
    scorecard_match = re.search(
        r"<h3>Final-year outcomes[^<]*</h3>\s*<div class='table-wrap'>(<table.*?</table>)",
        html,
        re.S,
    )
    assert scorecard_match is not None
    scorecard = scorecard_match.group(1)
    assert "<td>2</td>" in scorecard
    assert "<td>1</td>" not in scorecard

    core_section = html.split("Cash-flow case: savings", 1)[1].split(
        "Additional final-year grid metrics", 1
    )[0]
    assert "2y" in core_section
    assert "1y" not in core_section
    assert not output_path.with_name(output_path.name + ".tmp").exists()


def test_table_numbers_are_human_readable() -> None:
    frame = pl.DataFrame(
        {
            "Median wealth": [34972.1465, None],
            "Median TWR CAGR": [0.4059, None],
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


def test_withdrawal_is_unit_test_only_and_four_percent_annualized(
    tmp_path: Path,
) -> None:
    baseline = load_report_config(DEFAULT_PORTFOLIO_CONFIG)
    assert [case.name for case in baseline.cashflow_cases] == ["lump_sum", "savings"]

    config_path = tmp_path / "withdrawal_test.toml"
    config_path.write_text(SMALL_CONFIG)
    config = load_report_config(config_path)
    withdrawal = next(case for case in config.cashflow_cases if case.name == "withdrawal")
    assert withdrawal.quarterly_inflow == -100.0
    assert abs(withdrawal.quarterly_inflow) * 4 / config.start_capital == 0.04


def test_baseline_config_uses_fast_test_scope() -> None:
    config = load_report_config(DEFAULT_PORTFOLIO_CONFIG)
    assert config.num_scenarios == 100
    assert config.num_quarters == 80
    assert config.eval_years == (10, 20)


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
