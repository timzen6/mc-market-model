"""Vectorized portfolio mechanics on a fixed market log-return tensor.

Cash flows occur at quarter end, after market growth. Wealth paths therefore store
post-cash-flow values, while TWR factors isolate the preceding market movement.
"""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt

ASSET_NAMES = ("stocks", "bonds", "cash")
NUM_ASSETS = len(ASSET_NAMES)
RISKY_ASSETS = 2


class StrategyMode(StrEnum):
    BUY_AND_HOLD = "buy_and_hold"
    HARD_REBALANCING = "hard_rebalancing"


@dataclass(frozen=True)
class PortfolioConfig:
    start_capital: float
    quarterly_inflow: float
    target_weights: tuple[float, float, float]
    mode: StrategyMode

    def __post_init__(self) -> None:
        if not isinstance(self.mode, StrategyMode):
            raise ValueError("mode must be a StrategyMode.")
        if not np.isfinite(self.start_capital) or self.start_capital <= 0.0:
            raise ValueError("start_capital must be finite and > 0.")
        if not np.isfinite(self.quarterly_inflow):
            raise ValueError("quarterly_inflow must be finite.")
        weights = np.asarray(self.target_weights, dtype=np.float64)
        if weights.shape != (NUM_ASSETS,):
            raise ValueError("target_weights must contain stocks, bonds, and cash.")
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("target_weights must be finite and nonnegative.")
        if not np.isclose(weights.sum(), 1.0):
            raise ValueError("target_weights must sum to 1.")


@dataclass(frozen=True)
class PortfolioResult:
    wealth_path: npt.NDArray[np.float32]  # (scenarios, quarters), post cash flow
    twr_factors: npt.NDArray[np.float32]  # (scenarios, quarters), pre cash flow
    risk_sell_volume: npt.NDArray[np.float32]  # (scenarios, quarters, assets)
    cf_rebal_sufficient: npt.NDArray[np.bool_]  # (scenarios, quarters)
    trace_audit: npt.NDArray[np.float32]  # (min(5, scenarios), quarters, assets)


def run_portfolio(log_returns: npt.NDArray[np.float32], config: PortfolioConfig) -> PortfolioResult:
    """Apply one constant-allocation strategy to every scenario."""
    returns = np.asarray(log_returns, dtype=np.float64)
    if returns.ndim != 3 or returns.shape[2] != NUM_ASSETS:
        raise ValueError("log_returns must have shape (scenarios, quarters, 3).")
    num_scenarios, num_quarters, _ = returns.shape
    if num_scenarios < 1 or num_quarters < 1:
        raise ValueError("log_returns must contain at least one scenario and quarter.")

    weights = np.asarray(config.target_weights, dtype=np.float64)
    holdings = np.broadcast_to(config.start_capital * weights, (num_scenarios, NUM_ASSETS)).copy()
    previous_wealth = np.full(num_scenarios, config.start_capital, dtype=np.float64)
    active = np.ones(num_scenarios, dtype=np.bool_)

    wealth_path = np.empty((num_scenarios, num_quarters), dtype=np.float32)
    twr_factors = np.empty((num_scenarios, num_quarters), dtype=np.float32)
    risk_sell_volume = np.empty((num_scenarios, num_quarters, NUM_ASSETS), dtype=np.float32)
    cf_rebal_sufficient = np.empty((num_scenarios, num_quarters), dtype=np.bool_)
    audit_count = min(5, num_scenarios)
    trace_audit = np.empty((audit_count, num_quarters, NUM_ASSETS), dtype=np.float32)

    for quarter in range(num_quarters):
        holdings_pre = holdings * np.exp(returns[:, quarter, :])
        wealth_pre = holdings_pre.sum(axis=1)
        twr_factor = np.divide(
            wealth_pre,
            previous_wealth,
            out=np.ones(num_scenarios, dtype=np.float64),
            where=previous_wealth > 0.0,
        )
        twr_factors[:, quarter] = twr_factor.astype(np.float32)

        wealth_after_flow = wealth_pre + config.quarterly_inflow
        solvent = active & (wealth_after_flow > 0.0)
        post_holdings = np.zeros_like(holdings_pre)

        if config.mode is StrategyMode.HARD_REBALANCING:
            post_holdings[solvent] = wealth_after_flow[solvent, None] * weights[None, :]
        elif config.quarterly_inflow >= 0.0:
            post_holdings[:] = holdings_pre + config.quarterly_inflow * weights[None, :]
        else:
            # Proportional withdrawal preserves the drifted buy-and-hold weights.
            post_holdings[solvent] = (
                holdings_pre[solvent] * (wealth_after_flow[solvent] / wealth_pre[solvent])[:, None]
            )

        delta_holdings = post_holdings - holdings_pre
        sell_volume = np.maximum(0.0, -delta_holdings)
        risk_sell_volume[:, quarter, :] = sell_volume.astype(np.float32)

        tolerance = 1e-12 * np.maximum(1.0, wealth_pre)
        no_risky_sale = np.all(delta_holdings[:, :RISKY_ASSETS] >= -tolerance[:, None], axis=1)
        cf_rebal_sufficient[:, quarter] = solvent & no_risky_sale

        current_wealth = post_holdings.sum(axis=1)
        wealth_path[:, quarter] = current_wealth.astype(np.float32)
        trace_audit[:, quarter, :] = post_holdings[:audit_count].astype(np.float32)

        holdings = post_holdings
        previous_wealth = current_wealth
        active = solvent

    return PortfolioResult(
        wealth_path=wealth_path,
        twr_factors=twr_factors,
        risk_sell_volume=risk_sell_volume,
        cf_rebal_sufficient=cf_rebal_sufficient,
        trace_audit=trace_audit,
    )
