"""Shared data contracts for portfolio report generation and rendering."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl

from src.portfolio.engine import PortfolioConfig, StrategyMode
from src.portfolio.evaluation import allocation_grid
from src.portfolio.kelly import KellyAllocation, MarketMoments
from src.simulation.market import MacroSimulationResult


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
    grid_step: float
    kelly_gammas: tuple[float, ...]
    modes: tuple[StrategyMode, ...]
    cashflow_cases: tuple[CashflowCase, ...]
    reference_weights: tuple[float, float, float]

    def __post_init__(self) -> None:
        if self.seed < 0 or self.num_scenarios < 1 or self.num_quarters < 1:
            raise ValueError("seed must be >= 0 and simulation dimensions must be positive.")
        if not self.eval_years or len(set(self.eval_years)) != len(self.eval_years):
            raise ValueError("eval_years must be nonempty and unique.")
        if any(year < 1 or year * 4 > self.num_quarters for year in self.eval_years):
            raise ValueError("eval_years must fit within num_quarters.")
        if not self.kelly_gammas or any(gamma <= 0.0 for gamma in self.kelly_gammas):
            raise ValueError("kelly_gammas must be nonempty and positive.")
        if not self.modes or not self.cashflow_cases:
            raise ValueError("modes and cashflow_cases must be nonempty.")
        if len({case.name for case in self.cashflow_cases}) != len(self.cashflow_cases):
            raise ValueError("cashflow case names must be unique.")
        allocation_grid(self.grid_step)
        PortfolioConfig(
            start_capital=self.start_capital,
            quarterly_inflow=self.cashflow_cases[0].quarterly_inflow,
            target_weights=self.reference_weights,
            mode=self.modes[0],
        )


@dataclass(frozen=True)
class StrategyRun:
    case_name: str
    label: str
    config: PortfolioConfig
    gamma: float | None
    summary: pl.DataFrame
    scenario_metrics: pl.DataFrame | None
    trace_audit: npt.NDArray[np.float32] | None


@dataclass(frozen=True)
class ReportData:
    config: ReportConfig
    market_config_path: Path
    market: MacroSimulationResult
    moments: MarketMoments
    kelly: list[KellyAllocation]
    grid: pl.DataFrame
    reference_runs: list[StrategyRun]
    kelly_runs: list[StrategyRun]
