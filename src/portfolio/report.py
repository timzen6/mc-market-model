"""Reproducible CLI/HTML reporting for the V1 portfolio vertical slice."""

import json
import tomllib
from html import escape
from pathlib import Path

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
from src.portfolio.evaluation import (
    allocation_grid,
    evaluate_portfolio,
    run_allocation_grid,
)
from src.portfolio.kelly import kelly_allocations, stationary_simple_moments
from src.portfolio.report_format import MODE_LABELS, frame_html
from src.portfolio.report_model import CashflowCase, ReportConfig, ReportData, StrategyRun
from src.portfolio.report_plots import distribution_histogram, heatmap, pareto_figure
from src.portfolio.report_tables import (
    METRIC_LABELS,
    SUMMARY_COLUMNS,
    audit_frame,
    case_explanation,
    grid_panel,
    key_takeaways,
    labeled_summary,
)
from src.simulation.market import (
    DEFAULT_MACRO_CONFIG,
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

    parts.append("<section class='takeaways'>")
    parts.append(f"<h2>Key takeaways — {final_year} years</h2>")
    parts.append(
        "<p>Within each cash-flow case, across both modes and all grid allocations. "
        "The last objective requires q90 raw max DD ≤ 50%. These are simulation "
        "extrema, not recommendations.</p>"
    )
    add_table("Best grid allocations at the final evaluation year", key_takeaways(data, final_year))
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
        pl.concat([labeled_summary(run) for run in data.reference_runs])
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

    grid_size = len(allocation_grid(data.config.grid_step))
    for case in data.config.cashflow_cases:
        case_runs = [run for run in data.reference_runs if run.case_name == case.name]
        kelly_case_runs = [run for run in data.kelly_runs if run.case_name == case.name]
        if case.quarterly_inflow >= 0.0:
            median_column, q10_column = "median_multiple", "multiple_q10"
        else:
            median_column, q10_column = "median_wealth", "wealth_q10"
        parts.append(f"<h2>Cash-flow case: {escape(case.name)}</h2>")
        parts.append(f"<p>{escape(case_explanation(case))}</p>")
        parts.append(f"<h3>Core plots — {final_year} years</h3>")

        parts.append("<div class='plot-grid'>")
        for mode in data.config.modes:
            panel = grid_panel(data, case, mode, final_year)
            matching_kelly = [run for run in kelly_case_runs if run.config.mode is mode]
            title = f"Pareto · {MODE_LABELS[mode.value]} · {final_year}y"
            add_figure(
                title,
                pareto_figure(panel, matching_kelly, final_year, title, y_column=median_column),
            )
        parts.append("</div>")
        for metric in (median_column, q10_column, "max_drawdown_q90"):
            parts.append("<div class='plot-grid'>")
            for mode in data.config.modes:
                panel = grid_panel(data, case, mode, final_year)
                title = f"{METRIC_LABELS[metric]} · {MODE_LABELS[mode.value]} · {final_year}y"
                add_figure(title, heatmap(panel, metric, title, data.kelly))
            parts.append("</div>")

        additional_metric = "median_wealth" if case.quarterly_inflow >= 0.0 else "ruin_rate"
        parts.append("<details><summary>Additional final-year grid metrics</summary>")
        parts.append("<div class='plot-grid'>")
        for mode in data.config.modes:
            panel = grid_panel(data, case, mode, final_year)
            title = (
                f"{METRIC_LABELS[additional_metric]} · {MODE_LABELS[mode.value]} · {final_year}y"
            )
            add_figure(title, heatmap(panel, additional_metric, title, data.kelly))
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
                parts.append(f"<p><b>{METRIC_LABELS[metric]}:</b> N/A for this cash-flow case.</p>")
                continue
            title = f"{case.name} · {METRIC_LABELS[metric]} · all years"
            figure = distribution_histogram(pl.concat(frames), metric, title, METRIC_LABELS[metric])
            add_figure(title, figure)

        full_metrics = (
            pl.concat([labeled_summary(run) for run in case_runs])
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
                audit_frame(run, data.config.eval_years)
                .with_columns(pl.lit(run.config.mode.value).alias("mode"))
                .with_columns(pl.col("mode").replace_strict(MODE_LABELS, return_dtype=pl.String))
                for run in case_runs
            ]
        ).sort(["mode", "scenario", "quarter"])
        add_table("Post-trade holdings audit (first five paths; selected quarters)", audit)
        parts.append("</details>")

        kelly_outcomes = (
            pl.concat([labeled_summary(run) for run in kelly_case_runs])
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
                    panel = grid_panel(data, case, mode, eval_year)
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
                            f"{METRIC_LABELS[metric]} · {MODE_LABELS[mode.value]} · {eval_year}y"
                        )
                        add_figure(title, heatmap(panel, metric, title, data.kelly))
                    matching_kelly = [run for run in kelly_case_runs if run.config.mode is mode]
                    title = f"Pareto · {MODE_LABELS[mode.value]} · {eval_year}y"
                    add_figure(
                        title,
                        pareto_figure(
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
