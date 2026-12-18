"""Wealth fan charts and strategy overlays for focused portfolio reports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go  # type: ignore[import-untyped]

from src.portfolio.engine import StrategyMode

if TYPE_CHECKING:
    from src.portfolio.report import StrategyRun

MODE_LABELS = {
    StrategyMode.BUY_AND_HOLD.value: "Buy-and-hold",
    StrategyMode.HARD_REBALANCING.value: "Hard rebalancing",
}
ALLOCATION_COLORS = ("#0072B2", "#E69F00", "#009E73")


@dataclass(frozen=True)
class _FanSeries:
    times: npt.NDArray[np.float64]
    contributed: npt.NDArray[np.float64]
    q10: npt.NDArray[np.float64]
    q25: npt.NDArray[np.float64]
    median: npt.NDArray[np.float64]
    q75: npt.NDArray[np.float64]
    q90: npt.NDArray[np.float64]
    negative: npt.NDArray[np.float64]
    positive: npt.NDArray[np.float64]
    negative_id: int
    positive_id: int


def _fan_series(run: StrategyRun) -> _FanSeries:
    num_scenarios = run.wealth_path.shape[0]
    wealth = np.column_stack(
        (
            np.full(num_scenarios, run.config.start_capital, dtype=np.float64),
            run.wealth_path.astype(np.float64),
        )
    )
    quarters = wealth.shape[1] - 1
    times = np.arange(quarters + 1, dtype=np.float64) / 4.0
    contributed = run.config.start_capital + run.config.quarterly_inflow * np.arange(quarters + 1)
    q10, q25, median, q75, q90 = np.quantile(wealth, [0.10, 0.25, 0.50, 0.75, 0.90], axis=0)
    final_wealth = wealth[:, -1]
    negative_id = int(np.argmin(np.abs(final_wealth - np.quantile(final_wealth, 0.05))))
    positive_id = int(np.argmin(np.abs(final_wealth - np.quantile(final_wealth, 0.95))))
    if positive_id == negative_id and num_scenarios > 1:
        positive_id = next(int(idx) for idx in np.argsort(-final_wealth) if idx != negative_id)
    return _FanSeries(
        times=times,
        contributed=contributed,
        q10=q10,
        q25=q25,
        median=median,
        q75=q75,
        q90=q90,
        negative=wealth[negative_id],
        positive=wealth[positive_id],
        negative_id=negative_id,
        positive_id=positive_id,
    )


def fan_y_range(runs: list[StrategyRun]) -> tuple[float, float]:
    """Compute one shared, padded Y range for both modes of an allocation."""
    if not runs:
        raise ValueError("fan_y_range requires at least one strategy run.")
    series = [_fan_series(run) for run in runs]
    low = min(
        float(np.min(values))
        for item in series
        for values in (item.contributed, item.q10, item.negative, item.positive)
    )
    high = max(
        float(np.max(values))
        for item in series
        for values in (item.contributed, item.q90, item.negative, item.positive)
    )
    padding = 0.05 * (high - low) if high > low else 0.05 * max(high, 1.0)
    return (max(0.0, low - padding), high + padding)


def _style_figure(figure: go.Figure, title: str, subtitle: str, height: int) -> None:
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


def fan_chart(run: StrategyRun, y_range: tuple[float, float], title: str) -> go.Figure:
    """Plot quantile bands, contributed capital, median, and two real paths."""
    series = _fan_series(run)
    times = series.times
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=np.concatenate((times, times[::-1])),
            y=np.concatenate((series.q90, series.q10[::-1])),
            fill="toself",
            fillcolor="rgba(0, 114, 178, 0.10)",
            line={"width": 0},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=np.concatenate((times, times[::-1])),
            y=np.concatenate((series.q75, series.q25[::-1])),
            fill="toself",
            fillcolor="rgba(0, 114, 178, 0.24)",
            line={"width": 0},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=times,
            y=series.contributed,
            mode="lines",
            line={"color": "#666666", "width": 1.5, "dash": "dash"},
            showlegend=False,
            hovertemplate="Year=%{x:.2f}<br>Contributed=%{y:,.0f}<extra></extra>",
        )
    )
    for path, path_id, label, color in (
        (series.negative, series.negative_id, "Negative q05", "#D55E00"),
        (series.positive, series.positive_id, "Positive q95", "#0072B2"),
    ):
        figure.add_trace(
            go.Scatter(
                x=times,
                y=path,
                mode="lines",
                line={"color": color, "width": 1.2},
                showlegend=False,
                hovertemplate=(
                    f"{label} #{path_id}<br>Year=%{{x:.2f}}<br>Wealth=%{{y:,.0f}}<extra></extra>"
                ),
            )
        )
    figure.add_trace(
        go.Scatter(
            x=times,
            y=series.median,
            customdata=np.column_stack((series.q10, series.q25, series.q75, series.q90)),
            mode="lines",
            line={"color": "#111111", "width": 3},
            showlegend=False,
            hovertemplate=(
                "Year=%{x:.2f}<br>Median=%{y:,.0f}"
                "<br>q10=%{customdata[0]:,.0f}<br>q25=%{customdata[1]:,.0f}"
                "<br>q75=%{customdata[2]:,.0f}<br>q90=%{customdata[3]:,.0f}"
                "<extra></extra>"
            ),
        )
    )
    for path, path_id, label, color in (
        (series.negative, series.negative_id, "Negative q05", "#D55E00"),
        (series.positive, series.positive_id, "Positive q95", "#0072B2"),
    ):
        figure.add_trace(
            go.Scatter(
                x=[times[-1]],
                y=[path[-1]],
                mode="markers+text",
                text=[f"{label} #{path_id}"],
                textposition="middle right",
                textfont={"color": color, "size": 11},
                marker={"color": color, "size": 5},
                showlegend=False,
                cliponaxis=False,
                hovertemplate=(f"{label} #{path_id}<br>Final wealth=%{{y:,.0f}}<extra></extra>"),
            )
        )
    _style_figure(
        figure,
        title,
        "Bands: q10–q90 / q25–q75 · dashed = contributed capital",
        height=470,
    )
    figure.update_layout(margin={"l": 75, "r": 150, "t": 95, "b": 75})
    figure.update_xaxes(title_text="Year", tickformat=".0f", range=[0.0, float(times[-1] + 0.6)])
    figure.update_yaxes(title_text="Wealth", tickformat=",.0f", range=list(y_range))
    return figure


def overlay_chart(runs: list[StrategyRun], mode: StrategyMode, title: str) -> go.Figure:
    """Overlay median and q10 paths for all three allocations in one mode."""
    selected = [run for run in runs if run.config.mode is mode]
    if not selected:
        raise ValueError("overlay_chart requires at least one allocation in the selected mode.")
    series = [_fan_series(run) for run in selected]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=series[0].times,
            y=series[0].contributed,
            mode="lines",
            line={"color": "#777777", "width": 1.5, "dash": "dash"},
            showlegend=False,
            hovertemplate="Year=%{x:.2f}<br>Contributed=%{y:,.0f}<extra></extra>",
        )
    )
    for index, (run, item) in enumerate(zip(selected, series, strict=True)):
        color = ALLOCATION_COLORS[index % len(ALLOCATION_COLORS)]
        for values, suffix, width, dash in (
            (item.median, "median", 2.5, "solid"),
            (item.q10, "q10", 1.5, "dash"),
        ):
            figure.add_trace(
                go.Scatter(
                    x=item.times,
                    y=values,
                    mode="lines",
                    line={"color": color, "width": width, "dash": dash},
                    name=f"{run.label} {suffix}",
                    legendgroup=run.label,
                    hovertemplate=(
                        f"{run.label} {suffix}<br>Year=%{{x:.2f}}"
                        "<br>Wealth=%{y:,.0f}<extra></extra>"
                    ),
                )
            )
    _style_figure(
        figure,
        title,
        f"{MODE_LABELS[mode.value]} · solid = median · dashed = q10 · gray = contributed",
        height=520,
    )
    figure.update_layout(
        showlegend=True,
        legend={"orientation": "h", "y": -0.25, "x": 0.5, "xanchor": "center"},
        margin={"l": 75, "r": 40, "t": 95, "b": 140},
    )
    figure.update_xaxes(title_text="Year", tickformat=".0f")
    figure.update_yaxes(title_text="Wealth", tickformat=",.0f")
    return figure
