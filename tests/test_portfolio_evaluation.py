"""Numerical checks for distribution metrics, grid search, and Pareto selection."""

import numpy as np
import polars as pl
import pytest

from src.portfolio.engine import PortfolioConfig, PortfolioResult, StrategyMode
from src.portfolio.evaluation import (
    allocation_grid,
    evaluate_portfolio,
    pareto_front,
    run_allocation_grid,
)

WEIGHTS = (0.5, 0.3, 0.2)


def manual_result(
    wealth: list[list[float]],
    twr: list[list[float]],
    cf_sufficient: list[list[bool]] | None = None,
) -> PortfolioResult:
    wealth_array = np.asarray(wealth, dtype=np.float32)
    scenarios, quarters = wealth_array.shape
    if cf_sufficient is None:
        cf_sufficient = [[True] * quarters for _ in range(scenarios)]
    risk_sell = np.zeros((scenarios, quarters, 3), dtype=np.float32)
    risk_sell[0, :, 0] = 1.0
    risk_sell[1, :, 0] = 2.0
    risk_sell[0, :, 1] = 3.0
    risk_sell[1, :, 1] = 1.0
    risk_sell[:, :, 2] = 100.0
    return PortfolioResult(
        wealth_path=wealth_array,
        twr_factors=np.asarray(twr, dtype=np.float32),
        risk_sell_volume=risk_sell,
        cf_rebal_sufficient=np.asarray(cf_sufficient, dtype=np.bool_),
        trace_audit=np.zeros((scenarios, quarters, 3), dtype=np.float32),
    )


def test_summary_matches_hand_calculated_distribution_and_risk_metrics() -> None:
    result = manual_result(
        wealth=[[90.0, 110.0, 105.0, 130.0], [80.0, 70.0, 90.0, 60.0]],
        twr=[[1.0, 1.1, 1.0, 1.2], [1.0, 0.9, 1.0, 0.8]],
        cf_sufficient=[[True] * 4, [True, False, True, False]],
    )
    config = PortfolioConfig(100.0, 10.0, WEIGHTS, StrategyMode.HARD_REBALANCING)

    evaluation = evaluate_portfolio(result, config, (1,))
    row = evaluation.summary.row(0, named=True)

    assert row["median_wealth"] == pytest.approx(95.0)
    assert row["wealth_q10"] == pytest.approx(67.0)
    assert row["wealth_q25"] == pytest.approx(77.5)
    assert row["wealth_q75"] == pytest.approx(112.5)
    assert row["wealth_q90"] == pytest.approx(123.0)
    assert row["wealth_iqr"] == pytest.approx(35.0)
    assert row["wealth_q90_q10"] == pytest.approx(123.0 / 67.0)
    assert row["mean_log_wealth"] == pytest.approx((np.log(130.0) + np.log(60.0)) / 2)
    assert row["median_multiple"] == pytest.approx(95.0 / 140.0)
    assert row["multiple_q10"] == pytest.approx(67.0 / 140.0)
    assert row["median_twr_cagr"] == pytest.approx(0.02, abs=1e-6)
    assert row["median_max_drawdown"] == pytest.approx(0.25, abs=1e-6)
    assert row["max_drawdown_q90"] == pytest.approx(0.37, abs=1e-6)
    assert row["cf_rebal_sufficient_share"] == pytest.approx(0.75)
    assert row["ruin_rate"] is None
    assert row["median_stocks_sell_volume"] == pytest.approx(6.0)
    assert row["stocks_sell_volume_q90"] == pytest.approx(7.6)
    assert row["median_bonds_sell_volume"] == pytest.approx(8.0)
    assert row["bonds_sell_volume_q90"] == pytest.approx(11.2)


def test_withdrawal_summary_handles_ruin_zero_quantile_and_null_multiples() -> None:
    result = manual_result(
        wealth=[
            [100.0, 80.0, 0.0, 0.0],
            [100.0, 90.0, 0.0, 0.0],
            [100.0, 100.0, 100.0, 100.0],
        ],
        twr=[[1.0] * 4, [1.0] * 4, [1.0] * 4],
    )
    config = PortfolioConfig(100.0, -10.0, WEIGHTS, StrategyMode.BUY_AND_HOLD)

    evaluation = evaluate_portfolio(result, config, (1,))
    row = evaluation.summary.row(0, named=True)

    assert row["ruin_rate"] == pytest.approx(2.0 / 3.0)
    assert row["mean_log_wealth"] == pytest.approx(np.log(100.0))
    assert row["wealth_q10"] == pytest.approx(0.0)
    assert row["wealth_q90_q10"] is None
    assert row["median_multiple"] is None
    assert row["median_twr_cagr"] is None
    assert row["twr_cagr_q10"] is None
    assert row["twr_cagr_q90"] is None
    assert row["cf_rebal_sufficient_share"] is None
    assert evaluation.scenario_metrics.get_column("wealth_multiple").null_count() == 3
    assert evaluation.scenario_metrics.get_column("twr_cagr").null_count() == 3


def test_withdrawal_calibration_is_four_percent_annualized() -> None:
    config = PortfolioConfig(10_000.0, -100.0, WEIGHTS, StrategyMode.BUY_AND_HOLD)
    assert abs(config.quarterly_inflow) * 4 / config.start_capital == 0.04


def test_multiple_evaluation_years_and_invalid_horizons() -> None:
    result = manual_result(wealth=[[100.0] * 8, [100.0] * 8], twr=[[1.0] * 8, [1.0] * 8])
    config = PortfolioConfig(100.0, 0.0, WEIGHTS, StrategyMode.BUY_AND_HOLD)

    evaluation = evaluate_portfolio(result, config, (1, 2))
    assert evaluation.summary.get_column("eval_year").to_list() == [1, 2]
    assert evaluation.scenario_metrics.height == 4
    with pytest.raises(ValueError, match="horizon"):
        evaluate_portfolio(result, config, (3,))
    with pytest.raises(ValueError, match="unique"):
        evaluate_portfolio(result, config, (1, 1))


def test_allocation_grid_has_231_unique_simplex_weights() -> None:
    grid = allocation_grid(0.05)
    assert len(grid) == 231
    assert len(set(grid)) == 231
    assert all(np.isclose(sum(weights), 1.0) for weights in grid)
    assert all(min(weights) >= 0.0 for weights in grid)
    with pytest.raises(ValueError, match="divide 1"):
        allocation_grid(0.3)


def test_small_grid_runs_all_cases_modes_and_is_reproducible() -> None:
    returns = np.zeros((2, 4, 3), dtype=np.float32)
    arguments = (returns, 100.0, {"lump": 0.0, "save": 10.0})
    modes = (StrategyMode.BUY_AND_HOLD, StrategyMode.HARD_REBALANCING)

    first = run_allocation_grid(*arguments, modes, (1,), 0.5)
    second = run_allocation_grid(*arguments, modes, (1,), 0.5)

    assert first.height == 24
    assert first.equals(second)
    assert set(first.get_column("cashflow_case")) == {"lump", "save"}
    assert set(first.get_column("mode")) == {mode.value for mode in modes}
    weight_sums = first.select(
        pl.col("w_stocks") + pl.col("w_bonds") + pl.col("w_cash")
    ).to_series()
    assert weight_sums.to_list() == [1.0] * 24


def test_pareto_front_removes_dominated_points() -> None:
    metrics = pl.DataFrame(
        {
            "label": ["A", "B", "C", "D"],
            "median_wealth": [100.0, 120.0, 110.0, 90.0],
            "max_drawdown_q90": [0.20, 0.30, 0.35, 0.40],
        }
    )
    front = pareto_front(metrics)
    assert front.get_column("label").to_list() == ["A", "B"]
