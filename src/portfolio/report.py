"""Reproducible CLI/HTML reporting for the V1 portfolio vertical slice."""

import json
import tomllib
from dataclasses import dataclass
from functools import partial
from html import escape
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import plotly.express as px  # type: ignore[import-untyped]
import plotly.graph_objects as go  # type: ignore[import-untyped]
import polars as pl
from loguru import logger

from src.portfolio.engine import (
    ASSET_NAMES,
    PortfolioConfig,
    StrategyMode,
    run_portfolio,
)
from src.portfolio.evaluation import (
    allocation_grid,
    evaluate_portfolio,
    pareto_front,
    run_allocation_grid,
)
from src.portfolio.kelly import (
    KellyAllocation,
    MarketMoments,
    kelly_allocations,
    stationary_simple_moments,
)
from src.simulation.market import (
    DEFAULT_MACRO_CONFIG,
    MacroSimulationResult,
    MarketPhase,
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
SUMMARY_COLUMNS = [
    "eval_year",
    "median_wealth",
    "mean_log_wealth",
    "wealth_q10",
    "wealth_q25",
    "wealth_q75",
    "wealth_q90",
    "wealth_iqr",
    "wealth_q90_q10",
    "median_multiple",
    "multiple_q10",
    "multiple_q25",
    "multiple_q75",
    "multiple_q90",
    "multiple_iqr",
    "multiple_q90_q10",
    "median_twr_cagr",
    "twr_cagr_q10",
    "twr_cagr_q90",
    "median_max_drawdown",
    "max_drawdown_q90",
    "ruin_rate",
    "cf_rebal_sufficient_share",
    "median_stocks_sell_volume",
    "stocks_sell_volume_q90",
    "median_bonds_sell_volume",
    "bonds_sell_volume_q90",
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
    grid_step: float
    kelly_gammas: tuple[float, ...]
    modes: tuple[StrategyMode, ...]
    cashflow_cases: tuple[CashflowCase, ...]
    reference_weights: tuple[float, float, float]

    def __post_init__(self) -> None:
        if self.seed < 0 or self.num_scenarios < 1 or self.num_quarters < 1:
            raise ValueError("seed must be >= 0 and simulation dimensions must be positive.")
        if not self.eval_years or len(set(self.eval_years)) != len(self.eval_years):
            raise ValueError("eval_years must be nonempty and unique.")
        if any(year < 1 or year * 4 > self.num_quarters for year in self.eval_years):
            raise ValueError("eval_years must fit within num_quarters.")
        if not self.kelly_gammas or any(gamma <= 0.0 for gamma in self.kelly_gammas):
            raise ValueError("kelly_gammas must be nonempty and positive.")
        if not self.modes or not self.cashflow_cases:
            raise ValueError("modes and cashflow_cases must be nonempty.")
        if len({case.name for case in self.cashflow_cases}) != len(self.cashflow_cases):
            raise ValueError("cashflow case names must be unique.")
        allocation_grid(self.grid_step)
        PortfolioConfig(
            start_capital=self.start_capital,
            quarterly_inflow=self.cashflow_cases[0].quarterly_inflow,
            target_weights=self.reference_weights,
            mode=self.modes[0],
        )


@dataclass(frozen=True)
class StrategyRun:
    case_name: str
    label: str
    config: PortfolioConfig
    gamma: float | None
    summary: pl.DataFrame
    scenario_metrics: pl.DataFrame | None
    trace_audit: npt.NDArray[np.float32] | None


@dataclass(frozen=True)
class ReportData:
    config: ReportConfig
    market_config_path: Path
    market: MacroSimulationResult
    moments: MarketMoments
    kelly: list[KellyAllocation]
    grid: pl.DataFrame
    reference_runs: list[StrategyRun]
    kelly_runs: list[StrategyRun]


def _weight_triple(values: list[float]) -> tuple[float, float, float]:
    if len(values) != 3:
        raise ValueError("reference_weights must contain stocks, bonds, and cash.")
    return (float(values[0]), float(values[1]), float(values[2]))


def load_report_config(path: Path) -> ReportConfig:
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    cases = tuple(
        CashflowCase(name=str(name), quarterly_inflow=float(inflow))
        for name, inflow in raw["cashflow_cases"].items()
    )
    return ReportConfig(
        seed=int(raw["seed"]),
        num_scenarios=int(raw["num_scenarios"]),
        num_quarters=int(raw["num_quarters"]),
        start_capital=float(raw["start_capital"]),
        eval_years=tuple(int(year) for year in raw["eval_years"]),
        grid_step=float(raw["grid_step"]),
        kelly_gammas=tuple(float(gamma) for gamma in raw["kelly_gammas"]),
        modes=tuple(StrategyMode(str(mode)) for mode in raw["modes"]),
        cashflow_cases=cases,
        reference_weights=_weight_triple(raw["reference_weights"]),
    )


def _run_strategy(
    log_returns: npt.NDArray[np.float32],
    report_config: ReportConfig,
    case: CashflowCase,
    mode: StrategyMode,
    weights: tuple[float, float, float],
    label: str,
    gamma: float | None,
    keep_details: bool,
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
        label=label,
        config=config,
        gamma=gamma,
        summary=evaluation.summary,
        scenario_metrics=evaluation.scenario_metrics if keep_details else None,
        trace_audit=result.trace_audit if keep_details else None,
    )


def build_report_data(
    config: ReportConfig, market_config_path: Path = DEFAULT_MACRO_CONFIG
) -> ReportData:
    """Generate one market tensor and reuse it for every strategy comparison."""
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
    regimes = load_regime_params(market_config_path)
    transition = load_transition_matrix(market_config_path)
    moments = stationary_simple_moments(regimes, transition)
    kelly = kelly_allocations(moments, config.kelly_gammas)
    cases = {case.name: case.quarterly_inflow for case in config.cashflow_cases}

    logger.info("Running full allocation grid")
    grid = run_allocation_grid(
        log_returns=market.returns,
        start_capital=config.start_capital,
        cashflow_cases=cases,
        modes=config.modes,
        eval_years=config.eval_years,
        step=config.grid_step,
    )

    reference_runs = [
        _run_strategy(
            market.returns,
            config,
            case,
            mode,
            config.reference_weights,
            "reference",
            None,
            keep_details=True,
        )
        for case in config.cashflow_cases
        for mode in config.modes
    ]
    kelly_runs = [
        _run_strategy(
            market.returns,
            config,
            case,
            mode,
            allocation.weights,
            f"gamma_{allocation.gamma:g}",
            allocation.gamma,
            keep_details=False,
        )
        for case in config.cashflow_cases
        for mode in config.modes
        for allocation in kelly
    ]
    logger.info("Portfolio calculations complete")
    return ReportData(
        config=config,
        market_config_path=market_config_path,
        market=market,
        moments=moments,
        kelly=kelly,
        grid=grid,
        reference_runs=reference_runs,
        kelly_runs=kelly_runs,
    )


ColumnFormat = Literal["currency", "percent", "multiple", "decimal", "integer"]
MODE_LABELS = {
    StrategyMode.BUY_AND_HOLD.value: "Buy-and-hold",
    StrategyMode.HARD_REBALANCING.value: "Hard rebalancing",
}
MODE_COLORS = {"Buy-and-hold": "#0072B2", "Hard rebalancing": "#D55E00"}
TABLE_FORMATS: dict[str, ColumnFormat] = {
    "mean_log_wealth": "decimal",
    "utility": "decimal",
    "Utility": "decimal",
    "gamma": "decimal",
    "Gamma": "decimal",
    "eval_year": "integer",
    "Year": "integer",
    "scenario": "integer",
    "quarter": "integer",
}
for _column in (
    "median_wealth",
    "wealth_q10",
    "wealth_q25",
    "wealth_q75",
    "wealth_q90",
    "wealth_iqr",
    "median_stocks_sell_volume",
    "stocks_sell_volume_q90",
    "median_bonds_sell_volume",
    "bonds_sell_volume_q90",
    "Median wealth",
    "q10 wealth",
    "Wealth",
    "wealth",
    "stocks",
    "bonds",
    "cash",
):
    TABLE_FORMATS[_column] = "currency"
for _column in (
    "median_multiple",
    "multiple_q10",
    "multiple_q25",
    "multiple_q75",
    "multiple_q90",
    "multiple_iqr",
    "multiple_q90_q10",
    "wealth_q90_q10",
    "Median multiple",
    "q10 multiple",
):
    TABLE_FORMATS[_column] = "multiple"
for _column in (
    "median_twr_cagr",
    "twr_cagr_q10",
    "twr_cagr_q90",
    "median_max_drawdown",
    "max_drawdown_q90",
    "ruin_rate",
    "cf_rebal_sufficient_share",
    "w_stocks",
    "w_bonds",
    "w_cash",
    "probability",
    "mean",
    "Median TWR CAGR",
    "q90 max DD (raw)",
    "q90 max DD",
    "Ruin rate",
    "Inflow-only share",
    "Stocks",
    "Bonds",
    "Cash",
):
    TABLE_FORMATS[_column] = "percent"


def _format_value(value: object, column_format: ColumnFormat) -> str:
    if value is None:
        return "N/A"
    try:
        number = float(str(value))
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "N/A"
    if column_format == "currency" or column_format == "integer":
        return f"{number:,.0f}"
    if column_format == "percent":
        return f"{number:.1%}"
    if column_format == "multiple":
        return f"{number:,.2f}x"
    return f"{number:,.4f}".rstrip("0").rstrip(".")


def _frame_html(frame: pl.DataFrame) -> str:
    display = frame.to_pandas()
    for column in frame.columns:
        column_format = TABLE_FORMATS.get(column, "decimal")
        display[column] = display[column].map(partial(_format_value, column_format=column_format))
    return str(display.to_html(index=False, na_rep="N/A", classes="stats"))


def _audit_frame(run: StrategyRun, eval_years: tuple[int, ...]) -> pl.DataFrame:
    if run.trace_audit is None:
        raise ValueError("Audit details were not retained for this strategy run.")
    num_quarters = run.trace_audit.shape[1]
    quarters = sorted(
        {0, 1, 2, 3, *(year * 4 - 1 for year in eval_years)}.intersection(range(num_quarters))
    )
    rows = []
    for scenario in range(run.trace_audit.shape[0]):
        for quarter in quarters:
            holdings = run.trace_audit[scenario, quarter].astype(np.float64)
            rows.append(
                {
                    "scenario": scenario,
                    "quarter": quarter + 1,
                    "stocks": holdings[0],
                    "bonds": holdings[1],
                    "cash": holdings[2],
                    "wealth": holdings.sum(),
                }
            )
    return pl.DataFrame(rows).sort(["scenario", "quarter"])


def _is_percent_metric(metric: str) -> bool:
    return any(token in metric for token in ("drawdown", "ruin", "cagr", "share"))


def _is_multiple_metric(metric: str) -> bool:
    return "multiple" in metric or metric == "wealth_q90_q10"


def _value_hover(metric: str, variable: str) -> str:
    if _is_percent_metric(metric):
        return f"%{{{variable}:.1%}}"
    if _is_multiple_metric(metric):
        return f"%{{{variable}:.2f}}x"
    return f"%{{{variable}:,.0f}}"


def _axis_format(metric: str) -> tuple[str, str]:
    if _is_percent_metric(metric):
        return (".0%", "")
    if _is_multiple_metric(metric):
        return (".2f", "x")
    return (",.0f", "")


def _style_figure(figure: go.Figure, title: str, subtitle: str, height: int) -> go.Figure:
    figure.update_layout(
        template="plotly_white",
        title={
            "text": f"{title}<br><sup>{subtitle}</sup>",
            "x": 0.02,
            "xanchor": "left",
            "font": {"size": 16},
        },
        height=height,
        margin={"l": 75, "r": 95, "t": 95, "b": 75},
        font={"family": "Arial, sans-serif", "size": 12},
        hoverlabel={"bgcolor": "white"},
        showlegend=False,
    )
    return figure


def _heatmap(
    panel: pl.DataFrame,
    metric: str,
    title: str,
    kelly: list[KellyAllocation],
) -> go.Figure:
    stocks_values = sorted(float(value) for value in panel.get_column("w_stocks").unique())
    bonds_values = sorted(float(value) for value in panel.get_column("w_bonds").unique())
    stocks_index = {round(value, 12): idx for idx, value in enumerate(stocks_values)}
    bonds_index = {round(value, 12): idx for idx, value in enumerate(bonds_values)}
    values = np.full((len(bonds_values), len(stocks_values)), np.nan)
    for row in panel.iter_rows(named=True):
        value = row[metric]
        values[
            bonds_index[round(float(row["w_bonds"]), 12)],
            stocks_index[round(float(row["w_stocks"]), 12)],
        ] = float(value) if value is not None else np.nan

    risk_metric = any(token in metric for token in ("drawdown", "ruin"))
    tick_format, tick_suffix = _axis_format(metric)
    figure = go.Figure(
        go.Heatmap(
            x=stocks_values,
            y=bonds_values,
            z=values,
            colorscale="Magma" if risk_metric else "Viridis",
            colorbar={
                "title": {"text": metric.replace("_", " "), "side": "right"},
                "tickformat": tick_format,
                "ticksuffix": tick_suffix,
                "len": 0.72,
                "thickness": 14,
                "outlinewidth": 0,
            },
            hoverongaps=False,
            hovertemplate=(
                "Stocks=%{x:.1%}<br>Bonds=%{y:.1%}<br>"
                f"{metric.replace('_', ' ')}={_value_hover(metric, 'z')}<extra></extra>"
            ),
        )
    )
    for allocation in kelly:
        figure.add_trace(
            go.Scatter(
                x=[allocation.weights[0]],
                y=[allocation.weights[1]],
                mode="markers+text",
                text=[f"γ={allocation.gamma:g}"],
                textposition="top center",
                textfont={"color": "#111111", "size": 11},
                marker={
                    "color": "#D55E00",
                    "size": 12,
                    "symbol": "diamond",
                    "line": {"color": "white", "width": 1},
                },
                cliponaxis=False,
                showlegend=False,
                hovertemplate=(
                    f"Kelly γ={allocation.gamma:g}<br>Stocks=%{{x:.1%}}"
                    "<br>Bonds=%{y:.1%}<extra></extra>"
                ),
            )
        )
    subtitle = (
        "Lower is better · brighter = worse · diamonds = Kelly γ"
        if risk_metric
        else "Higher is better · brighter = higher · diamonds = Kelly γ"
    )
    _style_figure(figure, title, subtitle, height=480)
    figure.update_xaxes(title_text="Stocks weight", tickformat=".0%", range=[-0.03, 1.03])
    figure.update_yaxes(title_text="Bonds weight", tickformat=".0%", range=[-0.03, 1.03])
    return figure


def _pareto_figure(
    panel: pl.DataFrame,
    kelly_runs: list[StrategyRun],
    eval_year: int,
    title: str,
    y_column: str = "median_wealth",
) -> go.Figure:
    custom_data = np.column_stack(
        (
            panel.get_column("w_stocks").to_numpy(),
            panel.get_column("w_bonds").to_numpy(),
            panel.get_column("w_cash").to_numpy(),
        )
    )
    y_label = y_column.replace("_", " ")
    figure = go.Figure(
        go.Scatter(
            x=panel.get_column("max_drawdown_q90").to_numpy(),
            y=panel.get_column(y_column).to_numpy(),
            customdata=custom_data,
            mode="markers",
            marker={
                "color": panel.get_column("w_stocks").to_numpy(),
                "colorscale": "Viridis",
                "cmin": 0.0,
                "cmax": 1.0,
                "showscale": True,
                "colorbar": {
                    "title": {"text": "Stocks weight", "side": "right"},
                    "tickformat": ".0%",
                    "len": 0.72,
                    "thickness": 14,
                    "outlinewidth": 0,
                },
            },
            showlegend=False,
            hovertemplate=(
                "Stocks=%{customdata[0]:.1%}<br>Bonds=%{customdata[1]:.1%}"
                "<br>Cash=%{customdata[2]:.1%}<br>q90 max DD=%{x:.1%}<br>"
                f"{y_label}={_value_hover(y_column, 'y')}<extra></extra>"
            ),
        )
    )
    front = pareto_front(panel, growth_column=y_column)
    figure.add_trace(
        go.Scatter(
            x=front.get_column("max_drawdown_q90").to_list(),
            y=front.get_column(y_column).to_list(),
            mode="lines+markers",
            line={"color": "#222222", "width": 2},
            marker={"color": "#222222", "size": 6},
            showlegend=False,
            hovertemplate=(
                f"Pareto front<br>q90 max DD=%{{x:.1%}}<br>{y_label}="
                f"{_value_hover(y_column, 'y')}<extra></extra>"
            ),
        )
    )
    for run in kelly_runs:
        if run.gamma is None:
            continue
        row = run.summary.filter(pl.col("eval_year") == eval_year).row(0, named=True)
        figure.add_trace(
            go.Scatter(
                x=[row["max_drawdown_q90"]],
                y=[row[y_column]],
                mode="markers+text",
                text=[f"γ={run.gamma:g}"],
                textposition="top center",
                textfont={"color": "#111111", "size": 11},
                marker={
                    "color": "#D55E00",
                    "size": 12,
                    "symbol": "diamond",
                    "line": {"color": "white", "width": 1},
                },
                cliponaxis=False,
                showlegend=False,
                hovertemplate=(
                    f"Kelly γ={run.gamma:g}<br>q90 max DD=%{{x:.1%}}<br>"
                    f"{y_label}={_value_hover(y_column, 'y')}<extra></extra>"
                ),
            )
        )
    _style_figure(
        figure,
        title,
        "Top left = better · line = Pareto front · diamonds = Kelly γ",
        height=480,
    )
    figure.update_xaxes(title_text="q90 max DD (raw wealth)", tickformat=".0%")
    tick_format, tick_suffix = _axis_format(y_column)
    figure.update_yaxes(
        title_text=y_label,
        tickformat=tick_format,
        ticksuffix=tick_suffix,
    )
    return figure


def _grid_panel(
    data: ReportData, case: CashflowCase, mode: StrategyMode, eval_year: int
) -> pl.DataFrame:
    return data.grid.filter(
        (pl.col("cashflow_case") == case.name)
        & (pl.col("mode") == mode.value)
        & (pl.col("eval_year") == eval_year)
    )


def _best_allocation(
    panel: pl.DataFrame, value_column: str, max_drawdown: float | None = None
) -> dict[str, object] | None:
    if max_drawdown is not None:
        panel = panel.filter(pl.col("max_drawdown_q90") <= max_drawdown)
    if panel.is_empty():
        return None
    return panel.sort(
        [value_column, "mode", "w_stocks", "w_bonds"],
        descending=[True, False, False, False],
    ).row(0, named=True)


def _key_takeaways(data: ReportData, final_year: int) -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    objectives = (
        ("Highest median wealth", "median_wealth", None),
        ("Highest q10 wealth", "wealth_q10", None),
        ("Highest median (q90 DD ≤ 50%)", "median_wealth", 0.50),
    )
    for case in data.config.cashflow_cases:
        panel = data.grid.filter(
            (pl.col("cashflow_case") == case.name) & (pl.col("eval_year") == final_year)
        )
        for label, value_column, drawdown_limit in objectives:
            best = _best_allocation(panel, value_column, drawdown_limit)
            rows.append(
                {
                    "Case": case.name,
                    "Objective": label,
                    "Mode": MODE_LABELS[str(best["mode"])] if best else "N/A",
                    "Stocks": float(str(best["w_stocks"])) if best else None,
                    "Bonds": float(str(best["w_bonds"])) if best else None,
                    "Cash": float(str(best["w_cash"])) if best else None,
                    "Wealth": float(str(best[value_column])) if best else None,
                    "q90 max DD": float(str(best["max_drawdown_q90"])) if best else None,
                }
            )
    return pl.DataFrame(rows)


def _labeled_summary(run: StrategyRun) -> pl.DataFrame:
    return run.summary.with_columns(
        pl.lit(run.case_name).alias("case"),
        pl.lit(run.config.mode.value).alias("mode"),
        pl.lit(run.label).alias("allocation"),
        pl.lit(run.gamma).alias("gamma"),
        pl.lit(run.config.target_weights[0]).alias("w_stocks"),
        pl.lit(run.config.target_weights[1]).alias("w_bonds"),
        pl.lit(run.config.target_weights[2]).alias("w_cash"),
    )


def _case_explanation(case: CashflowCase) -> str:
    if case.quarterly_inflow > 0.0:
        return (
            f"Adds {case.quarterly_inflow:,.2f} at each quarter end. Deposits can mask "
            "losses in raw-wealth drawdown; inflow-only share shows when new money "
            "covers rebalancing without stocks/bonds sales."
        )
    if case.quarterly_inflow < 0.0:
        return (
            f"Withdraws {abs(case.quarterly_inflow):,.2f} at each quarter end. "
            "Multiples are N/A, ruin means zero wealth, and raw drawdown includes "
            "the withdrawals."
        )
    return (
        "One initial investment with no later cash flows. Wealth multiple uses "
        "initial capital as its denominator."
    )


def write_html_report(data: ReportData, output_path: Path) -> None:
    """Render tables and figures, then atomically replace the target HTML file."""
    portfolio_config = {
        "seed": data.config.seed,
        "num_scenarios": data.config.num_scenarios,
        "num_quarters": data.config.num_quarters,
        "start_capital": data.config.start_capital,
        "eval_years": data.config.eval_years,
        "grid_step": data.config.grid_step,
        "kelly_gammas": data.config.kelly_gammas,
        "modes": [mode.value for mode in data.config.modes],
        "cashflow_cases": {case.name: case.quarterly_inflow for case in data.config.cashflow_cases},
        "reference_weights": data.config.reference_weights,
    }
    with data.market_config_path.open("rb") as handle:
        market_config = tomllib.load(handle)
    config_json = json.dumps({"portfolio": portfolio_config, "market": market_config}, indent=2)
    reference_weights = ", ".join(
        f"{name} {weight:.0%}"
        for name, weight in zip(ASSET_NAMES, data.config.reference_weights, strict=True)
    )

    final_year = max(data.config.eval_years)
    intermediate_years = tuple(year for year in data.config.eval_years if year != final_year)
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><style>",
        "body{font-family:sans-serif;max-width:1400px;margin:auto;padding:1.5rem;line-height:1.45}",
        ".stats{border-collapse:collapse;font-size:0.8rem;margin-bottom:1rem}",
        ".stats td,.stats th{border:1px solid #ddd;padding:0.25rem;"
        "text-align:right;white-space:nowrap}",
        ".warning{background:#fff4ce;padding:0.8rem;border-left:4px solid #d49a00}",
        ".takeaways{background:#f4f7fb;border-left:4px solid #356aa0;padding:0.8rem 1rem}",
        ".table-wrap{overflow:auto;max-height:28rem;margin-bottom:1rem}",
        ".plot-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:1rem}",
        ".plot-card{min-width:0;overflow:hidden}",
        "details{margin:0.6rem 0;padding:0.4rem 0.7rem;border:1px solid #e3e3e3;border-radius:4px}",
        "summary{cursor:pointer;font-weight:600}",
        "pre{background:#f5f5f5;padding:1rem;overflow:auto}",
        "@media(max-width:600px){.plot-grid{grid-template-columns:1fr}}",
        "</style></head><body>",
        "<h1>Portfolio Engine V1</h1>",
        f"<p class='warning'>{DISCLAIMER}</p>",
    ]
    figure_count = 0

    def add_table(title: str, frame: pl.DataFrame) -> None:
        parts.append(f"<h3>{escape(title)}</h3>")
        parts.append(f"<div class='table-wrap'>{_frame_html(frame)}</div>")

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

    parts.append("<section class='takeaways'>")
    parts.append(f"<h2>Key takeaways — {final_year} years</h2>")
    parts.append(
        "<p>Within each cash-flow case, across both modes and all grid allocations. "
        "The last objective requires q90 raw max DD ≤ 50%. These are simulation "
        "extrema, not recommendations.</p>"
    )
    add_table(
        "Best grid allocations at the final evaluation year", _key_takeaways(data, final_year)
    )
    parts.append("</section>")

    parts.append("<details><summary>How to read this report</summary><ul>")
    parts.append(
        "<li>Each market scenario is one simulated path. Results are grouped by "
        "<b>cash-flow case</b> and <b>mode</b>; percentiles describe "
        f"{data.config.num_scenarios:,} paths, not a forecast or confidence interval.</li>"
    )
    parts.append(
        "<li><b>Median</b> is typical. <b>q10</b> is the bad tail: 10% of paths are "
        "lower. <b>q90 max drawdown</b> is the severe tail: 10% have a larger loss.</li>"
    )
    parts.append(
        "<li><b>TWR CAGR</b> removes cash-flow timing and is N/A for withdrawals. "
        "<b>Raw max drawdown</b> uses raw post-cash-flow wealth, so deposits and "
        "withdrawals affect it. <b>Multiple</b> is wealth divided by total paid in "
        "and is N/A for withdrawals.</li>"
    )
    parts.append(
        "<li><b>Buy-and-hold</b> lets weights drift; <b>hard rebalancing</b> restores "
        "targets quarterly. <b>Inflow-only share</b> applies to hard rebalancing "
        "with deposits.</li>"
    )
    parts.append(
        "<li>Heatmaps leave infeasible cells blank. Diamonds mark Kelly γ=1..5. "
        "On Pareto charts, top left is better and the line joins allocations not "
        "beaten on both measures.</li>"
    )
    parts.append(
        "<li>Every strategy reuses the same seeded market paths. Mean log wealth "
        "excludes zero-wealth paths; sale volumes exclude cash.</li></ul></details>"
    )
    parts.append("<details><summary>Run &amp; market configuration</summary>")
    parts.append(f"<pre>{escape(config_json)}</pre></details>")

    scorecard = (
        pl.concat([_labeled_summary(run) for run in data.reference_runs])
        .filter(pl.col("eval_year") == final_year)
        .with_columns(pl.col("mode").replace_strict(MODE_LABELS, return_dtype=pl.String))
        .sort(["case", "mode"])
        .select(
            [
                "case",
                "mode",
                "eval_year",
                "median_wealth",
                "wealth_q10",
                "median_multiple",
                "multiple_q10",
                "median_twr_cagr",
                "max_drawdown_q90",
                "ruin_rate",
                "cf_rebal_sufficient_share",
            ]
        )
        .rename(
            {
                "case": "Case",
                "mode": "Mode",
                "eval_year": "Year",
                "median_wealth": "Median wealth",
                "wealth_q10": "q10 wealth",
                "median_multiple": "Median multiple",
                "multiple_q10": "q10 multiple",
                "median_twr_cagr": "Median TWR CAGR",
                "max_drawdown_q90": "q90 max DD (raw)",
                "ruin_rate": "Ruin rate",
                "cf_rebal_sufficient_share": "Inflow-only share",
            }
        )
    )
    parts.append(f"<h2>Reference scorecard — {final_year} years</h2>")
    parts.append(
        f"<p>Reference weights: {escape(reference_weights)}. Each cash-flow case "
        "places Buy-and-hold next to Hard rebalancing; q10/q90 columns show bad tails.</p>"
    )
    add_table("Final-year outcomes: Buy-and-hold vs Hard rebalancing", scorecard)

    parts.append("<h2>Static Kelly/Merton baseline</h2>")
    parts.append(
        "<p>Diamond markers show these config-derived, one-period allocations. "
        "They are learning benchmarks, not regime-dynamic optima or recommendations.</p>"
    )
    kelly_frame = pl.DataFrame(
        [
            {
                "gamma": allocation.gamma,
                "w_stocks": allocation.weights[0],
                "w_bonds": allocation.weights[1],
                "w_cash": allocation.weights[2],
                "utility": allocation.utility,
            }
            for allocation in data.kelly
        ]
    )
    add_table(
        "Kelly allocations (gamma, weights, and quadratic utility)",
        kelly_frame.rename(
            {
                "gamma": "Gamma",
                "w_stocks": "Stocks",
                "w_bonds": "Bonds",
                "w_cash": "Cash",
                "utility": "Utility",
            }
        ),
    )
    parts.append("<details><summary>Kelly model inputs and limitations</summary>")
    parts.append(
        "<p>Moments mix the configured regimes using stationary probabilities and "
        "include between-regime variance. Cash is treated as risk-free at its mean "
        "return only for this baseline; simulated portfolio cash returns are unchanged.</p>"
    )
    add_table(
        "Stationary regime probabilities",
        pl.DataFrame(
            {
                "regime": [phase.name for phase in MarketPhase],
                "probability": data.moments.regime_probabilities,
            }
        ),
    )
    add_table(
        "Stationary quarterly simple-return means",
        pl.DataFrame({"asset": ASSET_NAMES, "mean": data.moments.mean}),
    )
    parts.append("</details>")

    metric_labels = {
        "wealth": "Terminal wealth",
        "wealth_multiple": "Wealth multiple",
        "median_wealth": "Median wealth",
        "wealth_q10": "q10 wealth",
        "median_multiple": "Median multiple",
        "multiple_q10": "q10 multiple",
        "max_drawdown_q90": "q90 max drawdown (raw wealth)",
        "ruin_rate": "Ruin rate",
    }
    grid_size = len(allocation_grid(data.config.grid_step))
    for case in data.config.cashflow_cases:
        case_runs = [run for run in data.reference_runs if run.case_name == case.name]
        kelly_case_runs = [run for run in data.kelly_runs if run.case_name == case.name]
        if case.quarterly_inflow >= 0.0:
            median_column, q10_column = "median_multiple", "multiple_q10"
        else:
            median_column, q10_column = "median_wealth", "wealth_q10"
        parts.append(f"<h2>Cash-flow case: {escape(case.name)}</h2>")
        parts.append(f"<p>{escape(_case_explanation(case))}</p>")
        parts.append(f"<h3>Core plots — {final_year} years</h3>")

        parts.append("<div class='plot-grid'>")
        for mode in data.config.modes:
            panel = _grid_panel(data, case, mode, final_year)
            matching_kelly = [run for run in kelly_case_runs if run.config.mode is mode]
            title = f"Pareto · {MODE_LABELS[mode.value]} · {final_year}y"
            add_figure(
                title,
                _pareto_figure(panel, matching_kelly, final_year, title, y_column=median_column),
            )
        parts.append("</div>")
        for metric in (median_column, q10_column, "max_drawdown_q90"):
            parts.append("<div class='plot-grid'>")
            for mode in data.config.modes:
                panel = _grid_panel(data, case, mode, final_year)
                title = f"{metric_labels[metric]} · {MODE_LABELS[mode.value]} · {final_year}y"
                add_figure(title, _heatmap(panel, metric, title, data.kelly))
            parts.append("</div>")

        additional_metric = "median_wealth" if case.quarterly_inflow >= 0.0 else "ruin_rate"
        parts.append("<details><summary>Additional final-year grid metrics</summary>")
        parts.append("<div class='plot-grid'>")
        for mode in data.config.modes:
            panel = _grid_panel(data, case, mode, final_year)
            title = (
                f"{metric_labels[additional_metric]} · {MODE_LABELS[mode.value]} · {final_year}y"
            )
            add_figure(title, _heatmap(panel, additional_metric, title, data.kelly))
        parts.append("</div></details>")

        parts.append(
            "<details><summary>Detailed distributions, full metrics & audit (all years)</summary>"
        )
        for metric in ("wealth", "wealth_multiple"):
            frames: list[pl.DataFrame] = []
            for run in case_runs:
                if run.scenario_metrics is None:
                    raise ValueError("Reference scenario metrics were not retained.")
                if (
                    run.scenario_metrics.get_column(metric).null_count()
                    == run.scenario_metrics.height
                ):
                    continue
                frames.append(
                    run.scenario_metrics.filter(pl.col(metric).is_not_null()).with_columns(
                        pl.lit(MODE_LABELS[run.config.mode.value]).alias("Mode"),
                        pl.concat_str(
                            [pl.col("eval_year").cast(pl.String), pl.lit(" years")]
                        ).alias("Year"),
                    )
                )
            if not frames:
                parts.append(f"<p><b>{metric_labels[metric]}:</b> N/A for this cash-flow case.</p>")
                continue
            title = f"{case.name} · {metric_labels[metric]} · all years"
            figure = px.histogram(
                pl.concat(frames),
                x=metric,
                color="Mode",
                color_discrete_map=MODE_COLORS,
                facet_row="Year",
                facet_col="Mode",
                histnorm="probability density",
                barmode="overlay",
                opacity=0.55,
                nbins=40,
            )
            _style_figure(figure, title, "Rows = years · columns = modes", height=650)
            figure.update_layout(bargap=0.05)
            tick_format, tick_suffix = _axis_format(metric)
            figure.update_xaxes(
                title_text=metric_labels[metric],
                tickformat=tick_format,
                ticksuffix=tick_suffix,
            )
            figure.update_traces(
                hovertemplate=(
                    f"{metric_labels[metric]}={_value_hover(metric, 'x')}"
                    "<br>Density=%{y:.3f}<extra></extra>"
                )
            )
            add_figure(title, figure)

        full_metrics = (
            pl.concat([_labeled_summary(run) for run in case_runs])
            .with_columns(pl.col("mode").replace_strict(MODE_LABELS, return_dtype=pl.String))
            .sort(["mode", "eval_year"])
            .select(["mode", *SUMMARY_COLUMNS])
        )
        parts.append(
            "<p>Mean log wealth excludes zero-wealth paths. Sale volumes are cumulative "
            "stocks/bonds sales through each evaluation year; cash is excluded.</p>"
        )
        add_table("Full distribution metrics (all computed percentiles)", full_metrics)
        audit = pl.concat(
            [
                _audit_frame(run, data.config.eval_years)
                .with_columns(pl.lit(run.config.mode.value).alias("mode"))
                .with_columns(pl.col("mode").replace_strict(MODE_LABELS, return_dtype=pl.String))
                for run in case_runs
            ]
        ).sort(["mode", "scenario", "quarter"])
        add_table("Post-trade holdings audit (first five paths; selected quarters)", audit)
        parts.append("</details>")

        kelly_outcomes = (
            pl.concat([_labeled_summary(run) for run in kelly_case_runs])
            .with_columns(pl.col("mode").replace_strict(MODE_LABELS, return_dtype=pl.String))
            .sort(["mode", "gamma", "eval_year"])
            .select(
                [
                    "mode",
                    "allocation",
                    "gamma",
                    "w_stocks",
                    "w_bonds",
                    "w_cash",
                    "eval_year",
                    "median_wealth",
                    "median_multiple",
                    "multiple_q10",
                    "median_twr_cagr",
                    "max_drawdown_q90",
                    "ruin_rate",
                ]
            )
            .rename(
                {
                    "mode": "Mode",
                    "allocation": "Allocation",
                    "gamma": "Gamma",
                    "w_stocks": "Stocks",
                    "w_bonds": "Bonds",
                    "w_cash": "Cash",
                    "eval_year": "Year",
                    "median_wealth": "Median wealth",
                    "median_multiple": "Median multiple",
                    "multiple_q10": "q10 multiple",
                    "median_twr_cagr": "Median TWR CAGR",
                    "max_drawdown_q90": "q90 max DD (raw)",
                    "ruin_rate": "Ruin rate",
                }
            )
        )
        parts.append("<details><summary>Kelly outcomes in this cash-flow case</summary>")
        parts.append(
            "<p>Static Kelly weights evaluated on the same paths; compare them with "
            "the empirical grid above and in the intermediate-year details.</p>"
        )
        add_table("Static Kelly allocations and simulated outcomes", kelly_outcomes)
        parts.append("</details>")

        if intermediate_years:
            parts.append(
                "<details><summary>Intermediate years — allocation grid & Pareto</summary>"
            )
            parts.append(
                f"<p>Each panel compares {grid_size} allocations on identical paths; "
                "blank heatmap cells are infeasible and diamonds mark Kelly.</p>"
            )
            for eval_year in intermediate_years:
                for mode in data.config.modes:
                    year_label = f"{eval_year} year{'s' if eval_year != 1 else ''}"
                    parts.append(
                        f"<details><summary>{MODE_LABELS[mode.value]} · {year_label}</summary>"
                    )
                    panel = _grid_panel(data, case, mode, eval_year)
                    if case.quarterly_inflow >= 0.0:
                        metrics = [
                            "median_wealth",
                            "median_multiple",
                            "multiple_q10",
                            "max_drawdown_q90",
                        ]
                    else:
                        metrics = [
                            "median_wealth",
                            "wealth_q10",
                            "max_drawdown_q90",
                            "ruin_rate",
                        ]
                    for metric in metrics:
                        title = (
                            f"{metric_labels[metric]} · {MODE_LABELS[mode.value]} · {eval_year}y"
                        )
                        add_figure(title, _heatmap(panel, metric, title, data.kelly))
                    matching_kelly = [run for run in kelly_case_runs if run.config.mode is mode]
                    title = f"Pareto · {MODE_LABELS[mode.value]} · {eval_year}y"
                    add_figure(
                        title,
                        _pareto_figure(
                            panel,
                            matching_kelly,
                            eval_year,
                            title,
                            y_column=median_column,
                        ),
                    )
                    parts.append("</details>")
            parts.append("</details>")

    parts.append("</body></html>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    temporary_path.write_text("\n".join(parts), encoding="utf-8")
    temporary_path.rename(output_path)
    logger.info("HTML report written to {}", output_path)
