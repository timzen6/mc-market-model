"""Focused strategy comparison report with wealth fan charts over time."""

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
from src.portfolio.evaluation import evaluate_portfolio
from src.portfolio.kelly import kelly_allocations, stationary_simple_moments
from src.portfolio.report_format import MODE_LABELS, format_value, frame_html
from src.portfolio.report_model import CashflowCase, ReportConfig, ReportData, StrategyRun
from src.portfolio.report_plots import fan_chart, fan_y_range, overlay_chart
from src.portfolio.report_tables import (
    case_explanation,
    comparison_table,
    setup_cashflows,
    strategy_label,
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
    """Render the focused setup, comparisons, and wealth-time visualizations."""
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

    parts.append("<details><summary>How to read this report</summary><ul>")
    parts.append(
        "<li>Fan bands show q10–q90 and q25–q75 across simulated paths. The solid "
        "black line is the median; the gray dashed line is cumulated contributed capital.</li>"
    )
    parts.append(
        "<li>Thin colored lines are real q05 and q95 outlier paths with scenario IDs. "
        "Both modes of an allocation share the same Y scale.</li>"
    )
    parts.append(
        "<li>Overlay lines show median (solid) and q10 (dashed) for all three "
        "allocations in Hard rebalancing. Higher wealth and lower drawdown are better.</li>"
    )
    parts.append(
        "<li>Multiples divide wealth by contributed capital at each evaluation year. "
        "Raw max drawdown includes cash-flow effects. Sales are median cumulative "
        "stocks/bonds volumes per path and are shown only for Hard rebalancing.</li>"
    )
    parts.append("</ul></details>")
    parts.append("<details><summary>Full config JSON</summary>")
    parts.append(f"<pre>{escape(config_json)}</pre></details>")

    parts.append("<details><summary>Static Kelly reference (one-period approximation)</summary>")
    parts.append(
        "<p>Config-derived learning reference only; it is not a regime-dynamic "
        "optimum or a recommendation. The three fixed strategies above drive the report.</p>"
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
        parts.append(
            "<p>Final comparison has exactly six rows. Sales columns show median "
            "cumulative volume per path and are N/A for Buy-and-hold.</p>"
        )
        add_table(
            f"Final comparison — {final_year} years",
            comparison_table(case_runs, final_year),
        )

        if intermediate_years:
            parts.append("<details><summary>Intermediate-year comparisons</summary>")
            for eval_year in intermediate_years:
                parts.append(f"<details><summary>{eval_year} years</summary>")
                add_table(
                    f"Comparison — {eval_year} years",
                    comparison_table(case_runs, eval_year),
                )
                parts.append("</details>")
            parts.append("</details>")

        parts.append("<h3>Wealth paths over time</h3>")
        for label in strategy_labels:
            allocation_runs = [run for run in case_runs if run.label == label]
            if len(allocation_runs) != len(config.modes):
                raise ValueError("each allocation must have one run per mode.")
            y_range = fan_y_range(allocation_runs)
            parts.append(f"<h4>{escape(label)} — {escape(asset_order)}</h4>")
            parts.append("<div class='plot-grid'>")
            for run in allocation_runs:
                title = f"{label} · {MODE_LABELS[run.config.mode.value]}"
                add_figure(title, fan_chart(run, y_range, title))
            parts.append("</div>")

        overlay_mode = (
            StrategyMode.HARD_REBALANCING
            if any(run.config.mode is StrategyMode.HARD_REBALANCING for run in case_runs)
            else config.modes[0]
        )
        title = f"{case.name} · Median and q10 · {MODE_LABELS[overlay_mode.value]}"
        add_figure(title, overlay_chart(case_runs, overlay_mode, title))

    parts.append("</body></html>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    temporary_path.write_text("\n".join(parts), encoding="utf-8")
    temporary_path.rename(output_path)
    logger.info("HTML report written to {}", output_path)
