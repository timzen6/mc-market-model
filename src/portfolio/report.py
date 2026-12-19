"""Focused hard-rebalancing report with setup, comparisons, and wealth fans."""

import json
import tomllib
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go  # type: ignore[import-untyped]
import polars as pl
from loguru import logger

from src.portfolio.engine import (
    ASSET_NAMES,
    PortfolioConfig,
    StrategyMode,
    run_portfolio,
)
from src.portfolio.evaluation import evaluate_portfolio
from src.portfolio.kelly import KellyAllocation, kelly_allocations, stationary_simple_moments
from src.portfolio.report_plots import (
    MODE_LABELS,
    fan_chart,
    fan_series,
    fan_y_range,
    overlay_chart,
)
from src.simulation.market import (
    DEFAULT_MACRO_CONFIG,
    generate_market_tensor,
    load_regime_params,
    load_transition_matrix,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PORTFOLIO_CONFIG = REPO_ROOT / "configs" / "portfolio_baseline.toml"
DISCLAIMER = (
    "Educational and recreational use only. Simulated paths are a statistical "
    "stress test, not a forecast or investment advice."
)
ColumnFormat = Literal["currency", "percent", "multiple", "decimal", "integer"]
TABLE_FORMATS: dict[str, ColumnFormat] = {
    "Gamma": "decimal",
    "Utility": "decimal",
    "Year": "integer",
    "q10 wealth": "currency",
    "Median wealth": "currency",
    "q90 wealth": "currency",
    "Stocks sold": "currency",
    "Bonds sold": "currency",
    "Quarterly flow": "currency",
    "Total contributed": "currency",
    "q10 multiple": "multiple",
    "Median multiple": "multiple",
    "q90 multiple": "multiple",
    "Median max DD": "percent",
    "q90 max DD": "percent",
    "Inflow-only (1st half)": "percent",
    "Inflow-only (full)": "percent",
    "Stocks": "percent",
    "Bonds": "percent",
    "Cash": "percent",
}
COMPARISON_COLUMNS = [
    "Case",
    "Allocation",
    "q10 wealth",
    "Median wealth",
    "q90 wealth",
    "q10 multiple",
    "Median multiple",
    "q90 multiple",
    "Median max DD",
    "q90 max DD",
    "Inflow-only (1st half)",
    "Inflow-only (full)",
    "Stocks sold",
    "Bonds sold",
]


@dataclass(frozen=True)
class CashflowCase:
    name: str
    quarterly_inflow: float


@dataclass(frozen=True)
class ReportConfig:
    seed: int
    num_scenarios: int
    num_quarters: int
    start_capital: float
    eval_years: tuple[int, ...]
    kelly_gammas: tuple[float, ...]
    modes: tuple[StrategyMode, ...]
    cashflow_cases: tuple[CashflowCase, ...]
    strategy_weights: tuple[tuple[float, float, float], ...]

    def __post_init__(self) -> None:
        if self.seed < 0 or self.num_scenarios < 1 or self.num_quarters < 1:
            raise ValueError("seed must be >= 0 and simulation dimensions must be positive.")
        if self.num_quarters % 4 != 0:
            raise ValueError("num_quarters must be a whole number of years.")
        if not self.eval_years or len(set(self.eval_years)) != len(self.eval_years):
            raise ValueError("eval_years must be nonempty and unique.")
        if any(year < 1 or year * 4 > self.num_quarters for year in self.eval_years):
            raise ValueError("eval_years must fit within num_quarters.")
        if max(self.eval_years) * 4 != self.num_quarters:
            raise ValueError("the final eval year must match num_quarters.")
        if not self.kelly_gammas or any(gamma <= 0.0 for gamma in self.kelly_gammas):
            raise ValueError("kelly_gammas must be nonempty and positive.")
        if not self.modes or not self.cashflow_cases:
            raise ValueError("modes and cashflow_cases must be nonempty.")
        if len({case.name for case in self.cashflow_cases}) != len(self.cashflow_cases):
            raise ValueError("cashflow case names must be unique.")
        if any(not np.isfinite(case.quarterly_inflow) for case in self.cashflow_cases):
            raise ValueError("quarterly_inflow must be finite for every cashflow case.")
        if not self.strategy_weights:
            raise ValueError("strategy_weights must be nonempty.")
        for weights in self.strategy_weights:
            PortfolioConfig(
                start_capital=self.start_capital,
                quarterly_inflow=self.cashflow_cases[0].quarterly_inflow,
                target_weights=weights,
                mode=self.modes[0],
            )


@dataclass(frozen=True)
class StrategyRun:
    case_name: str
    label: str
    config: PortfolioConfig
    summary: pl.DataFrame
    wealth_path: npt.NDArray[np.float32]


@dataclass(frozen=True)
class ReportData:
    config: ReportConfig
    market_config_path: Path
    kelly: list[KellyAllocation]
    strategies: list[StrategyRun]


def format_value(value: object, column_format: ColumnFormat) -> str:
    if value is None:
        return "N/A"
    if not isinstance(value, (int, float, np.number)) or isinstance(value, bool):
        return str(value)
    number = float(value)
    if not np.isfinite(number):
        return "N/A"
    if column_format == "currency" or column_format == "integer":
        return f"{number:,.0f}"
    if column_format == "percent":
        return f"{number:.1%}"
    if column_format == "multiple":
        return f"{number:,.2f}x"
    return f"{number:,.4f}".rstrip("0").rstrip(".")


def frame_html(frame: pl.DataFrame) -> str:
    """Render a Polars frame directly as escaped HTML with formatted cells."""
    header = "".join(f"<th>{escape(column)}</th>" for column in frame.columns)
    rows = []
    for row in frame.iter_rows():
        cells = "".join(
            f"<td>{escape(format_value(value, TABLE_FORMATS.get(column, 'decimal')))}</td>"
            for column, value in zip(frame.columns, row, strict=True)
        )
        rows.append(f"<tr>{cells}</tr>")
    body = "".join(rows)
    return f"<table class='stats'><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"


def strategy_label(weights: tuple[float, float, float]) -> str:
    return " / ".join(f"{weight * 100:g}" for weight in weights)


def setup_cashflows(config: ReportConfig) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "Case": case.name,
                "Quarterly flow": case.quarterly_inflow,
                "Total contributed": (
                    config.start_capital + config.num_quarters * case.quarterly_inflow
                ),
            }
            for case in config.cashflow_cases
        ]
    )


def comparison_table(runs: list[StrategyRun], config: ReportConfig, eval_year: int) -> pl.DataFrame:
    """Build sorted strategy rows with first and final inflow-only measurements."""
    if not runs:
        raise ValueError("comparison_table requires at least one strategy run.")
    case_order = {case.name: index for index, case in enumerate(config.cashflow_cases)}
    allocation_order = {
        strategy_label(weights): index for index, weights in enumerate(config.strategy_weights)
    }
    first_year = min(config.eval_years)
    final_year = max(config.eval_years)
    rows: list[dict[str, object]] = []
    for run in runs:
        summary = run.summary.filter(pl.col("eval_year") == eval_year).row(0, named=True)
        first = run.summary.filter(pl.col("eval_year") == first_year).row(0, named=True)
        full = run.summary.filter(pl.col("eval_year") == final_year).row(0, named=True)
        is_hard_rebalancing = run.config.mode is StrategyMode.HARD_REBALANCING
        rows.append(
            {
                "Case": run.case_name,
                "Allocation": run.label,
                "q10 wealth": summary["wealth_q10"],
                "Median wealth": summary["median_wealth"],
                "q90 wealth": summary["wealth_q90"],
                "q10 multiple": summary["multiple_q10"],
                "Median multiple": summary["median_multiple"],
                "q90 multiple": summary["multiple_q90"],
                "Median max DD": summary["median_max_drawdown"],
                "q90 max DD": summary["max_drawdown_q90"],
                "Inflow-only (1st half)": (
                    first["cf_rebal_sufficient_share"] if is_hard_rebalancing else None
                ),
                "Inflow-only (full)": (
                    full["cf_rebal_sufficient_share"] if is_hard_rebalancing else None
                ),
                "Stocks sold": (
                    summary["median_stocks_sell_volume"] if is_hard_rebalancing else None
                ),
                "Bonds sold": (
                    summary["median_bonds_sell_volume"] if is_hard_rebalancing else None
                ),
            }
        )
    rows.sort(
        key=lambda row: (
            case_order[str(row["Case"])],
            allocation_order[str(row["Allocation"])],
        )
    )
    return pl.DataFrame(rows).select(COMPARISON_COLUMNS)


def case_explanation(case: CashflowCase) -> str:
    if case.quarterly_inflow > 0.0:
        return (
            f"Adds {case.quarterly_inflow:,.2f} at each quarter end. The dashed "
            "contributed-capital line includes these deposits; raw drawdown is cash-flow-affected."
        )
    if case.quarterly_inflow < 0.0:
        return (
            f"Withdraws {abs(case.quarterly_inflow):,.2f} at each quarter end. "
            "Multiples and TWR CAGR are N/A; raw drawdown includes withdrawals."
        )
    return (
        "One initial investment with no later cash flows. The contributed-capital "
        "reference therefore remains flat."
    )


def _weight_triple(values: list[float], field: str) -> tuple[float, float, float]:
    if len(values) != 3:
        raise ValueError(f"{field} must contain stocks, bonds, and cash.")
    return (float(values[0]), float(values[1]), float(values[2]))


def load_report_config(path: Path) -> ReportConfig:
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    cases = tuple(
        CashflowCase(name=str(name), quarterly_inflow=float(inflow))
        for name, inflow in raw["cashflow_cases"].items()
    )
    strategy_weights = tuple(
        _weight_triple(weights, "strategy_weights") for weights in raw["strategy_weights"]
    )
    return ReportConfig(
        seed=int(raw["seed"]),
        num_scenarios=int(raw["num_scenarios"]),
        num_quarters=int(raw["num_quarters"]),
        start_capital=float(raw["start_capital"]),
        eval_years=tuple(int(year) for year in raw["eval_years"]),
        kelly_gammas=tuple(float(gamma) for gamma in raw["kelly_gammas"]),
        modes=tuple(StrategyMode(str(mode)) for mode in raw["modes"]),
        cashflow_cases=cases,
        strategy_weights=strategy_weights,
    )


def _run_strategy(
    log_returns: npt.NDArray[np.float32],
    report_config: ReportConfig,
    case: CashflowCase,
    mode: StrategyMode,
    weights: tuple[float, float, float],
) -> StrategyRun:
    config = PortfolioConfig(
        start_capital=report_config.start_capital,
        quarterly_inflow=case.quarterly_inflow,
        target_weights=weights,
        mode=mode,
    )
    result = run_portfolio(log_returns, config)
    evaluation = evaluate_portfolio(result, config, report_config.eval_years)
    return StrategyRun(
        case_name=case.name,
        label=strategy_label(weights),
        config=config,
        summary=evaluation.summary,
        wealth_path=result.wealth_path,
    )


def build_report_data(
    config: ReportConfig, market_config_path: Path = DEFAULT_MACRO_CONFIG
) -> ReportData:
    """Generate one market tensor and reuse it for every focused strategy."""
    logger.info(
        "Generating {} scenarios x {} quarters with seed {}",
        config.num_scenarios,
        config.num_quarters,
        config.seed,
    )
    market = generate_market_tensor(
        num_scenarios=config.num_scenarios,
        num_quarters=config.num_quarters,
        seed=config.seed,
        config_path=market_config_path,
    )
    moments = stationary_simple_moments(
        load_regime_params(market_config_path), load_transition_matrix(market_config_path)
    )
    kelly = kelly_allocations(moments, config.kelly_gammas)
    strategies = [
        _run_strategy(market.returns, config, case, mode, weights)
        for case in config.cashflow_cases
        for weights in config.strategy_weights
        for mode in config.modes
    ]
    logger.info("Completed {} focused strategy runs", len(strategies))
    return ReportData(
        config=config,
        market_config_path=market_config_path,
        kelly=kelly,
        strategies=strategies,
    )


def write_html_report(data: ReportData, output_path: Path) -> None:
    """Render setup, one sorted comparison, and shared-scale wealth fans."""
    config = data.config
    final_year = max(config.eval_years)
    intermediate_years = tuple(year for year in config.eval_years if year != final_year)
    asset_order = " / ".join(ASSET_NAMES)
    strategy_labels = [strategy_label(weights) for weights in config.strategy_weights]
    portfolio_config = {
        "seed": config.seed,
        "num_scenarios": config.num_scenarios,
        "num_quarters": config.num_quarters,
        "start_capital": config.start_capital,
        "eval_years": config.eval_years,
        "kelly_gammas": config.kelly_gammas,
        "modes": [mode.value for mode in config.modes],
        "cashflow_cases": {case.name: case.quarterly_inflow for case in config.cashflow_cases},
        "strategy_weights": config.strategy_weights,
    }
    with data.market_config_path.open("rb") as handle:
        market_config = tomllib.load(handle)
    config_json = json.dumps({"portfolio": portfolio_config, "market": market_config}, indent=2)

    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><style>",
        "body{font-family:sans-serif;max-width:1400px;margin:auto;padding:1.5rem;line-height:1.45}",
        ".stats{border-collapse:collapse;font-size:0.8rem;margin-bottom:1rem}",
        ".stats td,.stats th{border:1px solid #ddd;padding:0.25rem;"
        "text-align:right;white-space:nowrap}",
        ".warning{background:#fff4ce;padding:0.8rem;border-left:4px solid #d49a00}",
        ".setup{background:#f4f7fb;border-left:4px solid #356aa0;padding:0.8rem 1rem}",
        ".setup-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:0.6rem}",
        ".setup-card{background:white;padding:0.6rem;border:1px solid #dce3ec}",
        ".setup-card b{display:block;color:#456;margin-bottom:0.2rem}",
        ".table-wrap{overflow:auto;max-height:28rem;margin-bottom:1rem}",
        ".plot-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:1rem}",
        ".plot-card{min-width:0;overflow:hidden}",
        "details{margin:0.6rem 0;padding:0.4rem 0.7rem;border:1px solid #e3e3e3;border-radius:4px}",
        "summary{cursor:pointer;font-weight:600}",
        "pre{background:#f5f5f5;padding:1rem;overflow:auto}",
        "@media(max-width:600px){.plot-grid{grid-template-columns:1fr}}",
        "</style></head><body>",
        "<h1>Focused Portfolio Strategy Report</h1>",
        f"<p class='warning'>{DISCLAIMER}</p>",
    ]
    figure_count = 0

    def add_table(title: str, frame: pl.DataFrame) -> None:
        parts.append(f"<h3>{escape(title)}</h3>")
        parts.append(f"<div class='table-wrap'>{frame_html(frame)}</div>")

    def add_figure(title: str, figure: go.Figure) -> None:
        nonlocal figure_count
        figure_html = figure.to_html(
            full_html=False,
            include_plotlyjs="cdn" if figure_count == 0 else False,
        )
        parts.append(
            f"<div class='plot-card' role='img' aria-label='{escape(title)}'>{figure_html}</div>"
        )
        figure_count += 1

    parts.append("<section class='setup'><h2>Setup</h2><div class='setup-grid'>")
    setup_cards = (
        ("Start capital", format_value(config.start_capital, "currency")),
        (
            "Horizon",
            f"{config.num_quarters // 4} years / {config.num_quarters} quarters",
        ),
        ("Scenarios", f"{config.num_scenarios:,}"),
        ("Evaluation years", ", ".join(f"{year}y" for year in config.eval_years)),
    )
    for label, value in setup_cards:
        parts.append(f"<div class='setup-card'><b>{escape(label)}</b>{escape(value)}</div>")
    parts.append("</div>")
    add_table("Cashflow cases and total contributed capital", setup_cashflows(config))
    parts.append(
        f"<p><b>Allocations ({escape(asset_order)}):</b> {escape(' · '.join(strategy_labels))}</p>"
    )
    modes_text = " · ".join(MODE_LABELS[mode.value] for mode in config.modes)
    parts.append(f"<p><b>Modes:</b> {escape(modes_text)}</p></section>")

    parts.append(
        "<p>Sorted by case and allocation. Inflow-only compares the first and final "
        "evaluation years; sales are median cumulative volume per path.</p>"
    )
    add_table(
        f"Final comparison — {final_year} years",
        comparison_table(data.strategies, config, final_year),
    )
    if intermediate_years:
        parts.append("<details><summary>Intermediate-year comparisons</summary>")
        for eval_year in intermediate_years:
            year_label = f"{eval_year} year{'s' if eval_year != 1 else ''}"
            parts.append(f"<details><summary>{year_label}</summary>")
            add_table(
                f"Comparison — {year_label}",
                comparison_table(data.strategies, config, eval_year),
            )
            parts.append("</details>")
        parts.append("</details>")

    parts.append("<details><summary>How to read this report</summary><ul>")
    parts.append(
        "<li>Fan bands show q10–q90 and q25–q75. The solid black line is the median; "
        "the gray dashed line is contributed capital. All allocations in a case share "
        "one Y scale.</li>"
    )
    parts.append(
        "<li>Thin colored lines are real q05 and q95 outlier paths with scenario IDs. "
        "Overlay lines show median (solid) and q10 (dashed) in Hard rebalancing.</li>"
    )
    parts.append(
        "<li>Inflow-only columns compare the first and final evaluation years and are "
        "N/A without positive inflow. Multiples use contributed capital at each "
        "evaluation year; raw drawdown includes cash-flow effects.</li>"
    )
    parts.append(
        "<li>Sales are median cumulative stocks/bonds volumes per path and are shown "
        "only for Hard rebalancing.</li></ul></details>"
    )
    parts.append("<details><summary>Full config JSON</summary>")
    parts.append(f"<pre>{escape(config_json)}</pre></details>")

    parts.append("<details><summary>Static Kelly reference (one-period approximation)</summary>")
    parts.append(
        "<p>Config-derived learning reference only; it is not a regime-dynamic "
        "optimum or a recommendation. The fixed strategies above drive the report.</p>"
    )
    kelly_frame = pl.DataFrame(
        [
            {
                "Gamma": allocation.gamma,
                "Stocks": allocation.weights[0],
                "Bonds": allocation.weights[1],
                "Cash": allocation.weights[2],
                "Utility": allocation.utility,
            }
            for allocation in data.kelly
        ]
    )
    add_table("Static Kelly allocations", kelly_frame)
    parts.append("</details>")

    for case in config.cashflow_cases:
        case_runs = [run for run in data.strategies if run.case_name == case.name]
        parts.append(f"<h2>Cash-flow case: {escape(case.name)}</h2>")
        parts.append(f"<p>{escape(case_explanation(case))}</p>")
        parts.append("<h3>Wealth paths over time</h3>")
        case_series = [fan_series(run) for run in case_runs]
        y_range = fan_y_range(case_series)
        parts.append("<div class='plot-grid'>")
        for item in case_series:
            title = f"{item.label} · {MODE_LABELS[item.mode.value]}"
            add_figure(title, fan_chart(item, y_range, title))
        parts.append("</div>")

        overlay_mode = (
            StrategyMode.HARD_REBALANCING
            if any(item.mode is StrategyMode.HARD_REBALANCING for item in case_series)
            else config.modes[0]
        )
        title = f"{case.name} · Median and q10 · {MODE_LABELS[overlay_mode.value]}"
        add_figure(title, overlay_chart(case_series, overlay_mode, title))

    parts.append("</body></html>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    temporary_path.write_text("\n".join(parts), encoding="utf-8")
    temporary_path.replace(output_path)
    logger.info("HTML report written to {}", output_path)
