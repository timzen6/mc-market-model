"""Distribution, risk, and rebalancing metrics for portfolio results."""

from dataclasses import dataclass

import numpy as np
import polars as pl

from src.portfolio.engine import RISKY_ASSETS, PortfolioConfig, PortfolioResult, StrategyMode


@dataclass(frozen=True)
class EvaluationResult:
    summary: pl.DataFrame
    scenario_metrics: pl.DataFrame


def _validate_eval_years(eval_years: tuple[int, ...], num_quarters: int) -> None:
    if not eval_years or len(set(eval_years)) != len(eval_years):
        raise ValueError("eval_years must be nonempty and unique.")
    if any(year < 1 or year * 4 > num_quarters for year in eval_years):
        raise ValueError("eval_years must fit within the simulated quarterly horizon.")


def _scenario_metrics_at_year(
    result: PortfolioResult,
    config: PortfolioConfig,
    eval_year: int,
) -> pl.DataFrame:
    end = eval_year * 4 - 1
    num_scenarios = result.wealth_path.shape[0]
    wealth_path = result.wealth_path[:, : end + 1].astype(np.float64)
    wealth = wealth_path[:, -1]

    if config.quarterly_inflow >= 0.0:
        contributed = config.start_capital + config.quarterly_inflow * (end + 1)
        wealth_multiple = wealth / contributed
    else:
        wealth_multiple = np.full(num_scenarios, np.nan)

    if config.quarterly_inflow >= 0.0:
        twr = result.twr_factors[:, : end + 1].astype(np.float64)
        twr_cagr = np.expm1(4.0 * np.mean(np.log(twr), axis=1))
    else:
        # Neutral post-ruin factors would make withdrawal CAGRs misleading.
        twr_cagr = np.full(num_scenarios, np.nan)

    peaks = np.maximum.accumulate(
        np.column_stack((np.full(num_scenarios, config.start_capital), wealth_path)),
        axis=1,
    )[:, 1:]
    max_drawdown = np.max(1.0 - wealth_path / peaks, axis=1)

    meaningful_cf_ratio = (
        config.mode is StrategyMode.HARD_REBALANCING and config.quarterly_inflow > 0.0
    )
    if meaningful_cf_ratio:
        cf_ratio = result.cf_rebal_sufficient[:, : end + 1].mean(axis=1)
    else:
        cf_ratio = np.full(num_scenarios, np.nan)

    if config.quarterly_inflow < 0.0:
        ruin_indicator = (wealth == 0.0).astype(np.float64)
    else:
        ruin_indicator = np.full(num_scenarios, np.nan)

    risk_sell = result.risk_sell_volume[:, : end + 1, :RISKY_ASSETS].sum(axis=1, dtype=np.float64)
    return pl.DataFrame(
        {
            "eval_year": np.full(num_scenarios, eval_year, dtype=np.int32),
            "scenario": np.arange(num_scenarios, dtype=np.int32),
            "wealth": wealth,
            "wealth_multiple": wealth_multiple,
            "twr_cagr": twr_cagr,
            "max_drawdown": max_drawdown,
            "cf_rebal_sufficient_share": cf_ratio,
            "ruin_indicator": ruin_indicator,
            "stocks_sell_volume": risk_sell[:, 0],
            "bonds_sell_volume": risk_sell[:, 1],
        }
    ).with_columns(
        pl.when(pl.col("wealth") > 0.0)
        .then(pl.col("wealth").log())
        .otherwise(None)
        .alias("log_wealth"),
        pl.when(pl.col("wealth_multiple").is_finite())
        .then(pl.col("wealth_multiple"))
        .otherwise(None)
        .alias("wealth_multiple"),
        pl.when(pl.col("twr_cagr").is_finite())
        .then(pl.col("twr_cagr"))
        .otherwise(None)
        .alias("twr_cagr"),
        pl.when(pl.col("cf_rebal_sufficient_share").is_finite())
        .then(pl.col("cf_rebal_sufficient_share"))
        .otherwise(None)
        .alias("cf_rebal_sufficient_share"),
        pl.when(pl.col("ruin_indicator").is_finite())
        .then(pl.col("ruin_indicator"))
        .otherwise(None)
        .alias("ruin_indicator"),
    )


def _summarize(scenario_metrics: pl.DataFrame) -> pl.DataFrame:
    return (
        scenario_metrics.group_by("eval_year")
        .agg(
            pl.col("wealth").median().alias("median_wealth"),
            pl.col("wealth").quantile(0.10, interpolation="linear").alias("wealth_q10"),
            pl.col("wealth").quantile(0.25, interpolation="linear").alias("wealth_q25"),
            pl.col("wealth").quantile(0.75, interpolation="linear").alias("wealth_q75"),
            pl.col("wealth").quantile(0.90, interpolation="linear").alias("wealth_q90"),
            pl.col("log_wealth").mean().alias("mean_log_wealth"),
            pl.col("wealth_multiple").median().alias("median_multiple"),
            pl.col("wealth_multiple").quantile(0.10, interpolation="linear").alias("multiple_q10"),
            pl.col("wealth_multiple").quantile(0.25, interpolation="linear").alias("multiple_q25"),
            pl.col("wealth_multiple").quantile(0.75, interpolation="linear").alias("multiple_q75"),
            pl.col("wealth_multiple").quantile(0.90, interpolation="linear").alias("multiple_q90"),
            pl.col("twr_cagr").median().alias("median_twr_cagr"),
            pl.col("twr_cagr").quantile(0.10, interpolation="linear").alias("twr_cagr_q10"),
            pl.col("twr_cagr").quantile(0.90, interpolation="linear").alias("twr_cagr_q90"),
            pl.col("max_drawdown").median().alias("median_max_drawdown"),
            pl.col("max_drawdown").quantile(0.90, interpolation="linear").alias("max_drawdown_q90"),
            pl.col("ruin_indicator").mean().alias("ruin_rate"),
            pl.col("cf_rebal_sufficient_share").mean().alias("cf_rebal_sufficient_share"),
            pl.col("stocks_sell_volume").median().alias("median_stocks_sell_volume"),
            pl.col("stocks_sell_volume")
            .quantile(0.90, interpolation="linear")
            .alias("stocks_sell_volume_q90"),
            pl.col("bonds_sell_volume").median().alias("median_bonds_sell_volume"),
            pl.col("bonds_sell_volume")
            .quantile(0.90, interpolation="linear")
            .alias("bonds_sell_volume_q90"),
        )
        .with_columns(
            (pl.col("wealth_q75") - pl.col("wealth_q25")).alias("wealth_iqr"),
            pl.when(pl.col("wealth_q10") > 0.0)
            .then(pl.col("wealth_q90") / pl.col("wealth_q10"))
            .otherwise(None)
            .alias("wealth_q90_q10"),
            (pl.col("multiple_q75") - pl.col("multiple_q25")).alias("multiple_iqr"),
            pl.when(pl.col("multiple_q10") > 0.0)
            .then(pl.col("multiple_q90") / pl.col("multiple_q10"))
            .otherwise(None)
            .alias("multiple_q90_q10"),
        )
        .sort("eval_year")
    )


def evaluate_portfolio(
    result: PortfolioResult,
    config: PortfolioConfig,
    eval_years: tuple[int, ...],
) -> EvaluationResult:
    """Evaluate full scenario distributions at each requested year."""
    _validate_eval_years(eval_years, result.wealth_path.shape[1])
    scenario_metrics = pl.concat(
        [_scenario_metrics_at_year(result, config, year) for year in eval_years]
    ).sort(["eval_year", "scenario"])
    return EvaluationResult(
        summary=_summarize(scenario_metrics),
        scenario_metrics=scenario_metrics,
    )
