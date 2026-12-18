"""Focused setup and six-row strategy comparison tables."""

import polars as pl

from src.portfolio.engine import StrategyMode
from src.portfolio.report_format import MODE_LABELS
from src.portfolio.report_model import CashflowCase, ReportConfig, StrategyRun

COMPARISON_COLUMNS = [
    "Allocation",
    "Mode",
    "q10 wealth",
    "Median wealth",
    "q90 wealth",
    "q10 multiple",
    "Median multiple",
    "q90 multiple",
    "Median max DD",
    "q90 max DD",
    "Inflow-only share",
    "Stocks sold",
    "Bonds sold",
]


def strategy_label(weights: tuple[float, float, float]) -> str:
    """Format weights as a compact `stocks / bonds / cash` label."""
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


def comparison_table(runs: list[StrategyRun], eval_year: int) -> pl.DataFrame:
    """Build exactly six rows: three allocations times two modes."""
    if len(runs) != 6:
        raise ValueError("expected six strategy runs per cashflow case.")
    rows = []
    for run in runs:
        summary = run.summary.filter(pl.col("eval_year") == eval_year).row(0, named=True)
        is_hard_rebalancing = run.config.mode is StrategyMode.HARD_REBALANCING
        rows.append(
            {
                "Allocation": run.label,
                "Mode": MODE_LABELS[run.config.mode.value],
                "q10 wealth": summary["wealth_q10"],
                "Median wealth": summary["median_wealth"],
                "q90 wealth": summary["wealth_q90"],
                "q10 multiple": summary["multiple_q10"],
                "Median multiple": summary["median_multiple"],
                "q90 multiple": summary["multiple_q90"],
                "Median max DD": summary["median_max_drawdown"],
                "q90 max DD": summary["max_drawdown_q90"],
                "Inflow-only share": (
                    summary["cf_rebal_sufficient_share"] if is_hard_rebalancing else None
                ),
                "Stocks sold": (
                    summary["median_stocks_sell_volume"] if is_hard_rebalancing else None
                ),
                "Bonds sold": (
                    summary["median_bonds_sell_volume"] if is_hard_rebalancing else None
                ),
            }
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
