"""Hand-calculated checks for portfolio cash flows, rebalancing, and ruin."""

import numpy as np
import numpy.typing as npt
import pytest

from src.portfolio.engine import PortfolioConfig, StrategyMode, run_portfolio

WEIGHTS = (0.5, 0.3, 0.2)


def log_growth(*quarters: tuple[float, float, float]) -> npt.NDArray[np.float32]:
    return np.log(np.asarray(quarters, dtype=np.float64))[None, :, :].astype(np.float32)


def test_buy_and_hold_contributions_match_manual_path() -> None:
    returns = log_growth((1.1, 1.0, 1.0), (1.0, 1.2, 1.0))
    result = run_portfolio(
        returns,
        PortfolioConfig(100.0, 10.0, WEIGHTS, StrategyMode.BUY_AND_HOLD),
    )

    np.testing.assert_allclose(result.wealth_path[0], [115.0, 131.6], rtol=1e-6)
    np.testing.assert_allclose(result.twr_factors[0], [1.05, 121.6 / 115.0], rtol=1e-6)
    np.testing.assert_allclose(
        result.trace_audit[0], [[60.0, 33.0, 22.0], [65.0, 42.6, 24.0]], rtol=1e-6
    )
    np.testing.assert_array_equal(result.risk_sell_volume, 0.0)
    np.testing.assert_array_equal(result.cf_rebal_sufficient, True)


def test_hard_rebalancing_restores_weights_and_tracks_risky_sale() -> None:
    returns = log_growth((1.1, 1.0, 1.0), (1.0, 1.2, 1.0))
    result = run_portfolio(
        returns,
        PortfolioConfig(100.0, 10.0, WEIGHTS, StrategyMode.HARD_REBALANCING),
    )

    np.testing.assert_allclose(result.wealth_path[0], [115.0, 131.9], rtol=1e-6)
    np.testing.assert_allclose(
        result.trace_audit[0], [[57.5, 34.5, 23.0], [65.95, 39.57, 26.38]], rtol=1e-6
    )
    np.testing.assert_allclose(result.risk_sell_volume[0, 1], [0.0, 1.83, 0.0], atol=1e-6)
    np.testing.assert_array_equal(result.cf_rebal_sufficient[0], [True, False])
    for quarter in range(2):
        holdings = result.trace_audit[0, quarter].astype(np.float64)
        np.testing.assert_allclose(holdings / holdings.sum(), WEIGHTS, rtol=1e-6)


def test_buy_and_hold_withdrawal_is_proportional_to_drifted_holdings() -> None:
    returns = log_growth((1.0, 1.0, 1.0), (1.0, 1.0, 1.0))
    result = run_portfolio(
        returns,
        PortfolioConfig(100.0, -10.0, WEIGHTS, StrategyMode.BUY_AND_HOLD),
    )

    np.testing.assert_allclose(result.wealth_path[0], [90.0, 80.0], rtol=1e-6)
    np.testing.assert_allclose(
        result.trace_audit[0], [[45.0, 27.0, 18.0], [40.0, 24.0, 16.0]], rtol=1e-6
    )
    np.testing.assert_allclose(
        result.risk_sell_volume[0], [[5.0, 3.0, 2.0], [5.0, 3.0, 2.0]], rtol=1e-6
    )
    np.testing.assert_array_equal(result.cf_rebal_sufficient, False)


def test_withdrawal_ruin_is_permanent_and_later_twr_is_neutral() -> None:
    returns = np.zeros((1, 3, 3), dtype=np.float32)
    result = run_portfolio(
        returns,
        PortfolioConfig(100.0, -60.0, WEIGHTS, StrategyMode.HARD_REBALANCING),
    )

    np.testing.assert_allclose(result.wealth_path[0], [40.0, 0.0, 0.0], rtol=1e-6)
    np.testing.assert_allclose(result.twr_factors[0], [1.0, 1.0, 1.0], rtol=1e-6)
    np.testing.assert_allclose(result.trace_audit[0, 1:], 0.0, atol=1e-6)
    np.testing.assert_allclose(result.risk_sell_volume[0, 1], [20.0, 12.0, 8.0], rtol=1e-6)
    np.testing.assert_array_equal(result.cf_rebal_sufficient[0], [False, False, False])


def test_output_shapes_dtypes_and_five_path_audit_limit() -> None:
    returns = np.zeros((6, 4, 3), dtype=np.float32)
    result = run_portfolio(
        returns,
        PortfolioConfig(100.0, 0.0, WEIGHTS, StrategyMode.BUY_AND_HOLD),
    )

    assert result.wealth_path.shape == (6, 4)
    assert result.twr_factors.shape == (6, 4)
    assert result.risk_sell_volume.shape == (6, 4, 3)
    assert result.cf_rebal_sufficient.shape == (6, 4)
    assert result.trace_audit.shape == (5, 4, 3)
    assert result.wealth_path.dtype == np.float32
    assert result.twr_factors.dtype == np.float32
    assert result.risk_sell_volume.dtype == np.float32
    assert result.cf_rebal_sufficient.dtype == np.bool_
    assert result.trace_audit.dtype == np.float32


def test_invalid_config_and_return_shape_are_rejected() -> None:
    with pytest.raises(ValueError, match="start_capital"):
        PortfolioConfig(0.0, 0.0, WEIGHTS, StrategyMode.BUY_AND_HOLD)
    with pytest.raises(ValueError, match="sum to 1"):
        PortfolioConfig(100.0, 0.0, (0.5, 0.5, 0.5), StrategyMode.BUY_AND_HOLD)
    with pytest.raises(ValueError, match="nonnegative"):
        PortfolioConfig(100.0, 0.0, (1.5, -0.5, 0.0), StrategyMode.BUY_AND_HOLD)
    with pytest.raises(ValueError, match="shape"):
        run_portfolio(
            np.zeros((2, 4), dtype=np.float32),
            PortfolioConfig(100.0, 0.0, WEIGHTS, StrategyMode.BUY_AND_HOLD),
        )
