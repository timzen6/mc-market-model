import tomllib
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

NUM_ASSETS = 3  # 0: stocks, 1: bonds, 2: cash

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MACRO_CONFIG = REPO_ROOT / "configs" / "macro_baseline.toml"

# Seed material accepted by np.random.default_rng.
type SeedLike = int | np.random.SeedSequence


class MarketPhase(IntEnum):
    """Market phases mapped to 0-based matrix indices."""

    NORMAL = 0
    DEFLATION = 1
    RATE_HIKE = 2


class PhaseSimulator:
    """Vectorized Markov chain simulator for market phases."""

    def __init__(self, transition_matrix: npt.NDArray[np.float64]) -> None:
        self._validate_matrix(transition_matrix)
        self._cdf = np.cumsum(transition_matrix, axis=1)
        # Prevent floating-point drift (e.g., 0.9999999999999999)
        self._cdf[:, -1] = 1.0

    @staticmethod
    def _validate_matrix(matrix: npt.NDArray[np.float64]) -> None:
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("Transition matrix must be square.")
        if not np.allclose(matrix.sum(axis=1), 1.0):
            raise ValueError("Each row of the transition matrix must sum to 1.0.")

    def simulate(
        self,
        num_steps: int,
        num_scenarios: int = 1,
        initial_phase: MarketPhase = MarketPhase.NORMAL,
        seed: SeedLike | None = None,
    ) -> npt.NDArray[np.int8]:
        """Simulate multiple phase histories simultaneously.

        Returns an array of shape (num_scenarios, num_steps) with
        MarketPhase values as int8.
        """
        rng = np.random.default_rng(seed)
        rand_nums = rng.random((num_scenarios, num_steps - 1))

        histories = np.empty((num_scenarios, num_steps), dtype=np.int8)
        histories[:, 0] = initial_phase

        for t in range(1, num_steps):
            current_states = histories[:, t - 1]
            # Shape: (num_scenarios, num_phases)
            step_cdfs = self._cdf[current_states]
            # Broadcast (num_scenarios, 1) <= (num_scenarios, num_phases)
            histories[:, t] = (rand_nums[:, t - 1, None] <= step_cdfs).argmax(axis=1)

        return histories


@dataclass(frozen=True)
class RegimeParams:
    """Annualized simple-return parameters for a single market regime.

    ``mu_annual`` is the expected annual arithmetic (simple) return and
    ``sigma_annual`` the annualized volatility of simple returns, both real
    (inflation-adjusted). Conversion to log space happens in
    :func:`annual_simple_to_quarterly_log`.
    """

    mu_annual: tuple[float, float, float]  # (stocks, bonds, cash)
    sigma_annual: tuple[float, float, float]  # (stocks, bonds, cash)
    corr_stocks_bonds: float

    def __post_init__(self) -> None:
        if any(mu <= -1.0 for mu in self.mu_annual):
            raise ValueError("mu_annual must be > -1 (simple returns cannot fall below -100%).")
        if any(sigma <= 0.0 for sigma in self.sigma_annual):
            raise ValueError(
                "sigma_annual must be > 0 for every asset: zero variance makes the "
                "covariance matrix singular, so the Cholesky decomposition is undefined."
            )
        if not -1.0 < self.corr_stocks_bonds < 1.0:
            raise ValueError("corr_stocks_bonds must lie strictly inside (-1, 1).")


def annual_simple_to_quarterly_log(
    mu_annual: tuple[float, float, float],
    sigma_annual: tuple[float, float, float],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Convert annualized simple-return parameters to quarterly log-return parameters.

    Assumes lognormal returns. If the quarterly simple return R has
    E[1 + R] = g with g = (1 + mu_annual) ** 0.25 and Var[R] = s^2 with
    s = sigma_annual / 2, then log(1 + R) is normal with

        sigma_log^2 = ln(1 + s^2 / g^2)   and   mu_log = ln(g) - sigma_log^2 / 2.
    """
    mu_a = np.array(mu_annual, dtype=np.float64)
    sigma_a = np.array(sigma_annual, dtype=np.float64)
    if np.any(mu_a <= -1.0):
        raise ValueError("mu_annual must be > -1 (simple returns cannot fall below -100%).")
    growth_q = (1.0 + mu_a) ** 0.25  # E[1 + R_q]
    sigma_q_simple = sigma_a / 2.0  # sigma scales with sqrt(dt = 0.25)
    sigma_q_log = np.sqrt(np.log1p(sigma_q_simple**2 / growth_q**2))
    mu_q_log = np.log(growth_q) - 0.5 * sigma_q_log**2
    return mu_q_log, sigma_q_log


def _build_regime_arrays(
    regimes: list[RegimeParams],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Precompute quarterly log-space means (R, A) and Cholesky factors (R, A, A)."""
    num_regimes = len(regimes)

    # Store quarterly log-drift vectors for each regime -> shape: (R, 3)
    mu_q = np.empty((num_regimes, NUM_ASSETS), dtype=np.float64)
    # Store lower-triangular Cholesky matrices L for each regime -> shape: (R, 3, 3)
    cholesky_l = np.empty((num_regimes, NUM_ASSETS, NUM_ASSETS), dtype=np.float64)

    for idx, params in enumerate(regimes):
        # Config values are annualized simple returns; convert to quarterly log space.
        mu_q[idx], sigma_q = annual_simple_to_quarterly_log(params.mu_annual, params.sigma_annual)

        # Start with identity matrix (1.0 on diagonal, 0.0 elsewhere).
        # Cash (index 2) remains uncorrelated with stocks and bonds.
        corr = np.eye(NUM_ASSETS, dtype=np.float64)
        corr[0, 1] = params.corr_stocks_bonds
        corr[1, 0] = params.corr_stocks_bonds

        # Covariance matrix: Cov[i, j] = sigma[i] * sigma[j] * corr[i, j]
        cov_q = np.outer(sigma_q, sigma_q) * corr

        # Cholesky decomposition: finds lower-triangular L such that L @ L.T = cov_q.
        # Multiplying L with independent N(0, 1) draws produces correlated shocks.
        cholesky_l[idx] = np.linalg.cholesky(cov_q)

    return mu_q, cholesky_l


def generate_macro_returns(
    histories: npt.NDArray[np.int8],
    regimes: list[RegimeParams],
    seed: SeedLike | None = None,
) -> npt.NDArray[np.float32]:
    """Generate quarterly macro log-returns of shape (scenarios, steps, 3)."""
    mu_q, cholesky_l = _build_regime_arrays(regimes)
    num_scenarios, num_steps = histories.shape

    rng = np.random.default_rng(seed)
    # Draw independent standard normal shocks Z ~ N(0, 1) for all scenarios, steps, assets.
    # Shape: (S, T, 3)
    z = rng.standard_normal((num_scenarios, num_steps, NUM_ASSETS))

    # Fancy indexing: replace each regime ID (0, 1, 2) in histories (S, T)
    # with the corresponding drift vector or Cholesky matrix.
    mu_selected = mu_q[histories]  # Shape: (S, T, 3)
    l_selected = cholesky_l[histories]  # Shape: (S, T, 3, 3)

    # Batched matrix-vector multiplication: for every (s, t), compute L[s, t] @ z[s, t].
    # 'stij,stj->sti' sums over index j (columns of L * elements of z).
    # Result shape: (S, T, 3)
    shocks = np.einsum("stij,stj->sti", l_selected, z)

    # Combine deterministic drift and correlated random shocks, downcast to float32 to save RAM.
    result: npt.NDArray[np.float32] = (mu_selected + shocks).astype(np.float32)
    return result


def _asset_triple(values: list[float]) -> tuple[float, float, float]:
    """Validate a (stocks, bonds, cash) triple read from a config file."""
    if len(values) != NUM_ASSETS:
        raise ValueError(f"Expected exactly {NUM_ASSETS} values (stocks, bonds, cash).")
    return (values[0], values[1], values[2])


def load_regime_params(path: Path) -> list[RegimeParams]:
    """Load annualized regime parameters from a TOML config.

    Regimes must be listed in ``MarketPhase`` order so that config index i maps to
    phase i in the generated histories.
    """
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    raw_regimes: list[dict[str, Any]] = data["regimes"]
    expected_names = [phase.name for phase in MarketPhase]
    if [entry["name"] for entry in raw_regimes] != expected_names:
        raise ValueError(f"Config must define regimes in MarketPhase order: {expected_names}.")
    return [
        RegimeParams(
            mu_annual=_asset_triple(entry["mu_annual"]),
            sigma_annual=_asset_triple(entry["sigma_annual"]),
            corr_stocks_bonds=float(entry["corr_stocks_bonds"]),
        )
        for entry in raw_regimes
    ]


def load_transition_matrix(path: Path) -> npt.NDArray[np.float64]:
    """Load the regime transition matrix from the ``[transition]`` table of a TOML config.

    The table must define one row per regime in ``MarketPhase`` order; entry j of a
    row is the probability of transitioning to ``MarketPhase(j)`` next quarter.
    """
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    raw: dict[str, list[float]] = data["transition"]
    expected_names = [phase.name for phase in MarketPhase]
    if list(raw) != expected_names:
        raise ValueError(
            f"[transition] must define one row per regime in MarketPhase order: {expected_names}."
        )
    rows = [raw[name] for name in expected_names]
    if any(len(row) != len(MarketPhase) for row in rows):
        raise ValueError(f"Each [transition] row must have exactly {len(MarketPhase)} entries.")
    return np.array(rows, dtype=np.float64)


@dataclass(frozen=True)
class MacroSimulationResult:
    """Phase histories and log-returns of one macro run, consistent by construction."""

    histories: npt.NDArray[np.int8]  # (scenarios, quarters)
    returns: npt.NDArray[np.float32]  # (scenarios, quarters, assets)


def generate_market_tensor(
    num_scenarios: int,
    num_quarters: int,
    seed: int | None = None,
    config_path: Path = DEFAULT_MACRO_CONFIG,
    transition_matrix: npt.NDArray[np.float64] | None = None,
    initial_phase: MarketPhase = MarketPhase.NORMAL,
) -> MacroSimulationResult:
    """Generate the full macro market simulation in one call.

    Simulates the regime Markov chain for ``num_scenarios`` traces over
    ``num_quarters`` steps and turns the histories into correlated quarterly
    log-returns. The regime chain and the return shocks draw from independent
    child seeds spawned from ``seed``, so the two random streams never share a
    bit-generator state.

    Returns:
        A :class:`MacroSimulationResult` with the phase histories of shape
        (num_scenarios, num_quarters) and the float32 log-return tensor of shape
        (num_scenarios, num_quarters, 3) with assets ordered (stocks, bonds, cash),
        independent of capital or strategy.
    """
    if num_scenarios < 1 or num_quarters < 1:
        raise ValueError("num_scenarios and num_quarters must both be >= 1.")
    regimes = load_regime_params(config_path)
    if transition_matrix is None:
        transition_matrix = load_transition_matrix(config_path)
    phase_seed, returns_seed = np.random.SeedSequence(seed).spawn(2)
    histories = PhaseSimulator(transition_matrix).simulate(
        num_steps=num_quarters,
        num_scenarios=num_scenarios,
        initial_phase=initial_phase,
        seed=phase_seed,
    )
    returns = generate_macro_returns(histories, regimes, seed=returns_seed)
    return MacroSimulationResult(histories=histories, returns=returns)
