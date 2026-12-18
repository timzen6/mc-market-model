"""Consistent Plotly visualizations for portfolio HTML reports."""

import numpy as np
import plotly.express as px  # type: ignore[import-untyped]
import plotly.graph_objects as go  # type: ignore[import-untyped]
import polars as pl

from src.portfolio.evaluation import pareto_front
from src.portfolio.kelly import KellyAllocation
from src.portfolio.report_format import (
    MODE_COLORS,
    axis_format,
    value_hover,
)
from src.portfolio.report_model import StrategyRun


def style_figure(figure: go.Figure, title: str, subtitle: str, height: int) -> go.Figure:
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


def heatmap(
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
    tick_format, tick_suffix = axis_format(metric)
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
                f"{metric.replace('_', ' ')}={value_hover(metric, 'z')}<extra></extra>"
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
    style_figure(figure, title, subtitle, height=480)
    figure.update_xaxes(title_text="Stocks weight", tickformat=".0%", range=[-0.03, 1.03])
    figure.update_yaxes(title_text="Bonds weight", tickformat=".0%", range=[-0.03, 1.03])
    return figure


def pareto_figure(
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
                f"{y_label}={value_hover(y_column, 'y')}<extra></extra>"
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
                f"{value_hover(y_column, 'y')}<extra></extra>"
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
                    f"{y_label}={value_hover(y_column, 'y')}<extra></extra>"
                ),
            )
        )
    style_figure(
        figure,
        title,
        "Top left = better · line = Pareto front · diamonds = Kelly γ",
        height=480,
    )
    figure.update_xaxes(title_text="q90 max DD (raw wealth)", tickformat=".0%")
    tick_format, tick_suffix = axis_format(y_column)
    figure.update_yaxes(
        title_text=y_label,
        tickformat=tick_format,
        ticksuffix=tick_suffix,
    )
    return figure


def distribution_histogram(
    frame: pl.DataFrame, metric: str, title: str, metric_label: str
) -> go.Figure:
    """Build a formatted year-by-mode distribution comparison."""
    figure = px.histogram(
        frame,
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
    style_figure(figure, title, "Rows = years · columns = modes", height=650)
    figure.update_layout(bargap=0.05)
    tick_format, tick_suffix = axis_format(metric)
    figure.update_xaxes(
        title_text=metric_label,
        tickformat=tick_format,
        ticksuffix=tick_suffix,
    )
    figure.update_traces(
        hovertemplate=(
            f"{metric_label}={value_hover(metric, 'x')}<br>Density=%{{y:.3f}}<extra></extra>"
        )
    )
    return figure
