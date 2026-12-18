"""Shared data contracts for focused portfolio strategy reports."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl

from src.portfolio.engine import PortfolioConfig, StrategyMode
from src.portfolio.kelly import KellyAllocation


@dataclass(frozen=True)
class CashflowCase:
    name: str
    quarterly_inflow: float


@dataclass(frozen=True)
class ReportConfig:
    seed: int
    num_scenarios: int
    num_quarters: int
    start_capital: float
    eval_years: tuple[int, ...]
    kelly_gammas: tuple[float, ...]
    modes: tuple[StrategyMode, ...]
    cashflow_cases: tuple[CashflowCase, ...]
    strategy_weights: tuple[tuple[float, float, float], ...]

    def __post_init__(self) -> None:
        if self.seed < 0 or self.num_scenarios < 1 or self.num_quarters < 1:
            raise ValueError("seed must be >= 0 and simulation dimensions must be positive.")
        if self.num_quarters % 4 != 0:
            raise ValueError("num_quarters must be a whole number of years.")
        if not self.eval_years or len(set(self.eval_years)) != len(self.eval_years):
            raise ValueError("eval_years must be nonempty and unique.")
        if any(year < 1 or year * 4 > self.num_quarters for year in self.eval_years):
            raise ValueError("eval_years must fit within num_quarters.")
        if max(self.eval_years) * 4 != self.num_quarters:
            raise ValueError("the final eval year must match num_quarters.")
        if not self.kelly_gammas or any(gamma <= 0.0 for gamma in self.kelly_gammas):
            raise ValueError("kelly_gammas must be nonempty and positive.")
        if not self.modes or not self.cashflow_cases:
            raise ValueError("modes and cashflow_cases must be nonempty.")
        if len({case.name for case in self.cashflow_cases}) != len(self.cashflow_cases):
            raise ValueError("cashflow case names must be unique.")
        if len(self.strategy_weights) != 3 or len(set(self.strategy_weights)) != 3:
            raise ValueError("exactly three distinct strategy_weights are required.")
        if any(weights[2] != 0.0 for weights in self.strategy_weights):
            raise ValueError("strategy_weights must not allocate to cash.")
        for weights in self.strategy_weights:
            PortfolioConfig(
                start_capital=self.start_capital,
                quarterly_inflow=self.cashflow_cases[0].quarterly_inflow,
                target_weights=weights,
                mode=self.modes[0],
            )


@dataclass(frozen=True)
class StrategyRun:
    case_name: str
    label: str
    config: PortfolioConfig
    summary: pl.DataFrame
    wealth_path: npt.NDArray[np.float32]


@dataclass(frozen=True)
class ReportData:
    config: ReportConfig
    market_config_path: Path
    kelly: list[KellyAllocation]
    strategies: list[StrategyRun]
