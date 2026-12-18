"""Table-oriented data preparation for portfolio HTML reports."""

import numpy as np
import polars as pl

from src.portfolio.engine import StrategyMode
from src.portfolio.report_format import MODE_LABELS
from src.portfolio.report_model import CashflowCase, ReportData, StrategyRun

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
METRIC_LABELS = {
    "wealth": "Terminal wealth",
    "wealth_multiple": "Wealth multiple",
    "median_wealth": "Median wealth",
    "wealth_q10": "q10 wealth",
    "median_multiple": "Median multiple",
    "multiple_q10": "q10 multiple",
    "max_drawdown_q90": "q90 max drawdown (raw wealth)",
    "ruin_rate": "Ruin rate",
}


def audit_frame(run: StrategyRun, eval_years: tuple[int, ...]) -> pl.DataFrame:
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


def grid_panel(
    data: ReportData, case: CashflowCase, mode: StrategyMode, eval_year: int
) -> pl.DataFrame:
    return data.grid.filter(
        (pl.col("cashflow_case") == case.name)
        & (pl.col("mode") == mode.value)
        & (pl.col("eval_year") == eval_year)
    )


def best_allocation(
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


def key_takeaways(data: ReportData, final_year: int) -> pl.DataFrame:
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
            best = best_allocation(panel, value_column, drawdown_limit)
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


def labeled_summary(run: StrategyRun) -> pl.DataFrame:
    return run.summary.with_columns(
        pl.lit(run.case_name).alias("case"),
        pl.lit(run.config.mode.value).alias("mode"),
        pl.lit(run.label).alias("allocation"),
        pl.lit(run.gamma).alias("gamma"),
        pl.lit(run.config.target_weights[0]).alias("w_stocks"),
        pl.lit(run.config.target_weights[1]).alias("w_bonds"),
        pl.lit(run.config.target_weights[2]).alias("w_cash"),
    )


def case_explanation(case: CashflowCase) -> str:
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
