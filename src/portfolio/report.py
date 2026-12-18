"""Reproducible CLI/HTML reporting for the V1 portfolio vertical slice."""

import json
import tomllib
from dataclasses import dataclass
from html import escape
from pathlib import Path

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


def _frame_html(frame: pl.DataFrame) -> str:
    display = frame.with_columns(pl.col(pl.Float32, pl.Float64).cast(pl.Float64).round(6))
    return str(display.to_pandas().to_html(index=False, na_rep="N/A", classes="stats"))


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

    figure = go.Figure(
        go.Heatmap(
            x=stocks_values,
            y=bonds_values,
            z=values,
            colorbar={"title": metric},
            hovertemplate=(
                "stocks=%{x:.2%}<br>bonds=%{y:.2%}<br>" + metric + "=%{z:.4f}<extra></extra>"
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
                marker={"color": "red", "size": 11, "symbol": "x"},
                name=f"Kelly γ={allocation.gamma:g}",
            )
        )
    figure.update_layout(title=title, xaxis_title="Stocks weight", yaxis_title="Bonds weight")
    figure.update_xaxes(tickformat=".0%")
    figure.update_yaxes(tickformat=".0%", scaleanchor="x", scaleratio=1)
    return figure


def _pareto_figure(
    panel: pl.DataFrame,
    kelly_runs: list[StrategyRun],
    eval_year: int,
    title: str,
) -> go.Figure:
    figure = px.scatter(
        panel,
        x="max_drawdown_q90",
        y="median_wealth",
        color="w_stocks",
        hover_data=["w_stocks", "w_bonds", "w_cash"],
    )
    front = pareto_front(panel)
    figure.add_trace(
        go.Scatter(
            x=front.get_column("max_drawdown_q90").to_list(),
            y=front.get_column("median_wealth").to_list(),
            mode="lines+markers",
            name="Pareto front",
            line={"color": "black"},
        )
    )
    for run in kelly_runs:
        if run.gamma is None:
            continue
        row = run.summary.filter(pl.col("eval_year") == eval_year).row(0, named=True)
        figure.add_trace(
            go.Scatter(
                x=[row["max_drawdown_q90"]],
                y=[row["median_wealth"]],
                mode="markers+text",
                text=[f"γ={run.gamma:g}"],
                textposition="top center",
                marker={"color": "red", "size": 11, "symbol": "x"},
                name=f"Kelly γ={run.gamma:g}",
            )
        )
    figure.update_layout(
        title=title,
        xaxis_title="q90 max drawdown (raw wealth, cash-flow-affected)",
        yaxis_title="Median terminal wealth",
    )
    figure.update_xaxes(tickformat=".0%")
    return figure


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

    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><style>",
        "body{font-family:sans-serif;max-width:1500px;margin:auto;padding:2rem}",
        ".stats{border-collapse:collapse;font-size:0.85rem;margin-bottom:2rem}",
        ".stats td,.stats th{border:1px solid #ddd;padding:0.3rem;text-align:right}",
        ".warning{background:#fff4ce;padding:1rem;border-left:4px solid #d49a00}",
        "pre{background:#f5f5f5;padding:1rem;overflow:auto}",
        "</style></head><body>",
        "<h1>Portfolio Engine V1</h1>",
        f"<p class='warning'>{DISCLAIMER}</p>",
        "<p>Max drawdown uses raw post-cash-flow wealth and is therefore cash-flow-affected.</p>",
        "<h2>Run &amp; market configuration</h2>",
        f"<pre>{escape(config_json)}</pre>",
    ]
    figure_count = 0

    def add_table(title: str, frame: pl.DataFrame) -> None:
        parts.append(f"<h3>{escape(title)}</h3>")
        parts.append(_frame_html(frame))

    def add_figure(title: str, figure: go.Figure) -> None:
        nonlocal figure_count
        parts.append(f"<h3>{escape(title)}</h3>")
        parts.append(
            figure.to_html(
                full_html=False,
                include_plotlyjs="cdn" if figure_count == 0 else False,
            )
        )
        figure_count += 1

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
    add_table("Static Kelly/Merton allocations (one-period approximation)", kelly_frame)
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

    for run in data.reference_runs:
        prefix = f"Reference {run.case_name} / {run.config.mode.value}"
        add_table(prefix, run.summary.select(SUMMARY_COLUMNS))
        if run.scenario_metrics is None:
            raise ValueError("Reference scenario metrics were not retained.")
        for metric in ("wealth", "wealth_multiple"):
            if run.scenario_metrics.get_column(metric).null_count() == run.scenario_metrics.height:
                parts.append(f"<p>{escape(prefix)}: {metric} is N/A for this cash-flow case.</p>")
                continue
            plot_frame = run.scenario_metrics.filter(pl.col(metric).is_not_null()).with_columns(
                pl.col("eval_year").cast(pl.String)
            )
            figure = px.histogram(
                plot_frame,
                x=metric,
                facet_col="eval_year",
                histnorm="probability density",
                nbins=40,
            )
            figure.update_layout(title=f"{prefix}: {metric} distribution", bargap=0.05)
            add_figure(f"{prefix}: {metric} distribution", figure)
        add_table(f"{prefix}: post-trade audit", _audit_frame(run, data.config.eval_years))

    for case in data.config.cashflow_cases:
        for mode in data.config.modes:
            runs = [
                run
                for run in data.kelly_runs
                if run.case_name == case.name and run.config.mode is mode
            ]
            frames = [
                run.summary.with_columns(
                    pl.lit(run.label).alias("allocation"),
                    pl.lit(run.gamma).alias("gamma"),
                    pl.lit(run.config.target_weights[0]).alias("w_stocks"),
                    pl.lit(run.config.target_weights[1]).alias("w_bonds"),
                    pl.lit(run.config.target_weights[2]).alias("w_cash"),
                )
                for run in runs
            ]
            columns = [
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
            add_table(
                f"Kelly versus grid: {case.name} / {mode.value}",
                pl.concat(frames).select(columns),
            )

    for case in data.config.cashflow_cases:
        for mode in data.config.modes:
            for eval_year in data.config.eval_years:
                panel = data.grid.filter(
                    (pl.col("cashflow_case") == case.name)
                    & (pl.col("mode") == mode.value)
                    & (pl.col("eval_year") == eval_year)
                )
                prefix = f"{case.name} / {mode.value} / {eval_year}y"
                metrics = ["median_wealth"]
                if case.quarterly_inflow >= 0.0:
                    metrics.extend(["median_multiple", "multiple_q10"])
                metrics.append("max_drawdown_q90")
                if case.quarterly_inflow < 0.0:
                    metrics.append("ruin_rate")
                for metric in metrics:
                    add_figure(
                        f"{prefix}: {metric}",
                        _heatmap(panel, metric, f"{prefix}: {metric}", data.kelly),
                    )
                matching_kelly = [
                    run
                    for run in data.kelly_runs
                    if run.case_name == case.name and run.config.mode is mode
                ]
                add_figure(
                    f"{prefix}: Pareto front",
                    _pareto_figure(
                        panel,
                        matching_kelly,
                        eval_year,
                        f"{prefix}: median growth versus q90 raw-wealth drawdown",
                    ),
                )

    parts.append(f"<p class='warning'>{DISCLAIMER}</p></body></html>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    temporary_path.write_text("\n".join(parts), encoding="utf-8")
    temporary_path.rename(output_path)
    logger.info("HTML report written to {}", output_path)
