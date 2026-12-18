"""Human-readable table, axis, and hover formatting for portfolio reports."""

from functools import partial
from typing import Literal

import numpy as np
import polars as pl

from src.portfolio.engine import StrategyMode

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


def format_value(value: object, column_format: ColumnFormat) -> str:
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


def frame_html(frame: pl.DataFrame) -> str:
    """Render a Polars frame with consistent human-readable numeric cells."""
    display = frame.to_pandas()
    for column in frame.columns:
        column_format = TABLE_FORMATS.get(column, "decimal")
        display[column] = display[column].map(partial(format_value, column_format=column_format))
    return str(display.to_html(index=False, na_rep="N/A", classes="stats"))


def is_percent_metric(metric: str) -> bool:
    return any(token in metric for token in ("drawdown", "ruin", "cagr", "share"))


def is_multiple_metric(metric: str) -> bool:
    return "multiple" in metric or metric == "wealth_q90_q10"


def value_hover(metric: str, variable: str) -> str:
    if is_percent_metric(metric):
        return f"%{{{variable}:.1%}}"
    if is_multiple_metric(metric):
        return f"%{{{variable}:.2f}}x"
    return f"%{{{variable}:,.0f}}"


def axis_format(metric: str) -> tuple[str, str]:
    if is_percent_metric(metric):
        return (".0%", "")
    if is_multiple_metric(metric):
        return (".2f", "x")
    return (",.0f", "")
