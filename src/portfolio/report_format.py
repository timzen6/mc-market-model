"""Human-readable table and setup-value formatting for portfolio reports."""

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
    "Inflow-only share": "percent",
    "Stocks": "percent",
    "Bonds": "percent",
    "Cash": "percent",
}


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
