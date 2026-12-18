"""Stage-1 macro market generator: Markov regimes and correlated log-returns.

Array axes are consistently ordered as ``(scenario, quarter, asset)``. A scenario
is one possible market history, not a forecast. The deliberately small model uses
regime persistence to create clusters of similar returns and Cholesky-transformed
normal shocks to create contemporaneous asset dependence. It is an educational
statistical stress test, not investment advice.
"""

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
    """Market phases whose integer values are also matrix row/column indices.

    ``IntEnum`` keeps phase names readable while allowing the values to be used
    directly as NumPy indices. The declaration order is therefore a data-format
    contract: regime configs and transition matrices must use the same order.
    """

    NORMAL = 0
    DEFLATION = 1
    RATE_HIKE = 2


class PhaseSimulator:
    """Simulate many Markov chains, vectorized across scenarios.

    A transition-matrix row gives ``P(next phase | current phase)``. Time cannot
    be vectorized away because each state depends on the previous one, but all
    scenarios can be advanced together in each time step.
    """

    def __init__(self, transition_matrix: npt.NDArray[np.float64]) -> None:
        self._validate_matrix(transition_matrix)
        # axis=1 cumulatively sums across columns within each row, not down rows.
        # Row i becomes the CDF used when the current phase is i:
        # [p(i->0), p(i->0)+p(i->1), ..., 1].
        self._cdf = np.cumsum(transition_matrix, axis=1)
        # A uniform draw is below 1. Force the final endpoint to exactly 1 so
        # floating-point drift (e.g. 0.9999999999999999) cannot leave it unmatched.
        self._cdf[:, -1] = 1.0

    @staticmethod
    def _validate_matrix(matrix: npt.NDArray[np.float64]) -> None:
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("Transition matrix must be square.")
        # sum(axis=1) reduces the columns, leaving one sum per current phase.
        # allclose tolerates tiny representation errors in decimal probabilities.
        if not np.allclose(matrix.sum(axis=1), 1.0):
            raise ValueError("Each row of the transition matrix must sum to 1.0.")

    def simulate(
        self,
        num_steps: int,
        num_scenarios: int = 1,
        initial_phase: MarketPhase = MarketPhase.NORMAL,
        seed: SeedLike | None = None,
    ) -> npt.NDArray[np.int8]:
        """Simulate phase histories by inverse-CDF sampling.

        Returns an array of shape (num_scenarios, num_steps) with
        MarketPhase values as int8.
        """
        # default_rng creates a Generator with an explicit local random stream,
        # avoiding NumPy's legacy global random state. A seed makes it reproducible.
        rng = np.random.default_rng(seed)
        # One U(0, 1) draw per scenario and transition, with shape (S, T - 1).
        # Drawing the whole array at once avoids a Python loop over scenarios.
        rand_nums = rng.random((num_scenarios, num_steps - 1))

        # np.empty allocates without initializing; the initial column and every
        # loop iteration below fill all entries. int8 is compact and sufficient
        # because the values are the small integer codes defined by MarketPhase.
        histories = np.empty((num_scenarios, num_steps), dtype=np.int8)
        # ':' selects every scenario; 0 selects the first time column.
        histories[:, 0] = initial_phase

        for t in range(1, num_steps):
            # This is one current-state vector of shape (S,), not a scalar state.
            current_states = histories[:, t - 1]
            # Advanced indexing gathers one CDF row per scenario. The result has
            # shape (S, P), where P is the number of phases.
            step_cdfs = self._cdf[current_states]
            # None is shorthand for np.newaxis: (S,) becomes (S, 1). Broadcasting
            # then compares each draw with every CDF entry in its scenario's row,
            # producing a boolean array of shape (S, P).
            # argmax(axis=1) finds the first True in each row (True > False), which
            # is the first CDF endpoint >= the draw: inverse-CDF sampling. The
            # forced final endpoint guarantees that every row contains a True.
            histories[:, t] = (rand_nums[:, t - 1, None] <= step_cdfs).argmax(axis=1)

        return histories


@dataclass(frozen=True)
class RegimeParams:
    """Annualized simple-return parameters for a single market regime.

    ``mu_annual`` is the expected annual arithmetic (simple) return and
    ``sigma_annual`` the annualized volatility of simple returns, both real
    (inflation-adjusted). Simple returns are intuitive in configuration files;
    the simulator converts them to log returns, which add over time and exponentiate
    to simple returns strictly above -100%. Conversion happens in
    :func:`annual_simple_to_quarterly_log`.

    Each regime has its own conditional distribution. Persistence in the regime
    chain therefore creates clusters of similar returns without hard-coding
    individual crashes or rallies.
    """

    mu_annual: tuple[float, float, float]  # (stocks, bonds, cash)
    sigma_annual: tuple[float, float, float]  # (stocks, bonds, cash)
    # Cash is modeled as uncorrelated with the other assets in _build_regime_arrays.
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

    The formulas are applied element-wise to all three assets by NumPy ufuncs,
    so no Python loop over stocks, bonds, and cash is needed.
    """
    # ndarrays make the arithmetic below element-wise. Keep intermediate math in
    # float64 for accuracy; only the final large return tensor is downcast to float32.
    mu_a = np.array(mu_annual, dtype=np.float64)
    sigma_a = np.array(sigma_annual, dtype=np.float64)
    # The comparison creates a boolean array; np.any reduces it to one bool.
    # A growth factor of zero or less would make the logarithmic model invalid.
    if np.any(mu_a <= -1.0):
        raise ValueError("mu_annual must be > -1 (simple returns cannot fall below -100%).")

    # Modeling choice: split annual growth geometrically over four quarters.
    # This is an assumption about the quarterly distribution, not a market identity.
    growth_q = (1.0 + mu_a) ** 0.25  # E[1 + R_q]
    # Volatility scales with sqrt(time) under the model's quarterly scaling
    # assumption: sigma_annual * sqrt(0.25) = sigma_annual / 2.
    sigma_q_simple = sigma_a / 2.0
    # log1p(x) computes ln(1 + x) accurately even when x is tiny (notably cash).
    # sqrt, log1p, **, and / all operate element-wise on the three asset values.
    sigma_q_log = np.sqrt(np.log1p(sigma_q_simple**2 / growth_q**2))
    # For X ~ N(mu_log, sigma_log^2), E[exp(X)] = exp(mu_log + sigma_log^2 / 2).
    # Subtracting the variance term preserves expected growth g. Omitting this
    # Jensen correction would confuse log drift with expected simple return.
    mu_q_log = np.log(growth_q) - 0.5 * sigma_q_log**2
    return mu_q_log, sigma_q_log


def _build_regime_arrays(
    regimes: list[RegimeParams],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Precompute quarterly log-space means (R, A) and Cholesky factors (R, A, A).

    R is the number of regimes and A the number of assets. Stacking the parameters
    by regime lets the return generator select them with integer phase histories.
    """
    num_regimes = len(regimes)

    # np.empty allocates uninitialized storage; the loop fills every regime row.
    # Quarterly log-drift vectors for each regime -> shape: (R, A).
    mu_q = np.empty((num_regimes, NUM_ASSETS), dtype=np.float64)
    # Lower-triangular Cholesky matrices L for each regime -> shape: (R, A, A).
    cholesky_l = np.empty((num_regimes, NUM_ASSETS, NUM_ASSETS), dtype=np.float64)

    # Only the small regime dimension needs a loop; scenarios and quarters are
    # handled later with array operations.
    for idx, params in enumerate(regimes):
        # Config values are annualized simple returns; convert to quarterly log space.
        mu_q[idx], sigma_q = annual_simple_to_quarterly_log(params.mu_annual, params.sigma_annual)

        # np.eye creates an identity matrix: ones on the diagonal and zeros elsewhere.
        # A correlation matrix has unit diagonal; setting both off-diagonal entries
        # preserves symmetry. Cash (index 2) stays uncorrelated by modeling choice.
        corr = np.eye(NUM_ASSETS, dtype=np.float64)
        corr[0, 1] = params.corr_stocks_bonds
        corr[1, 0] = params.corr_stocks_bonds

        # np.outer(sigma, sigma) creates an A-by-A matrix with entries sigma_i*sigma_j.
        # Element-wise multiplication by corr then gives Cov[i, j] =
        # sigma[i] * sigma[j] * corr[i, j], including the covariances off diagonal.
        cov_q = np.outer(sigma_q, sigma_q) * corr

        # Cholesky finds lower-triangular L such that L @ L.T = cov_q. If z contains
        # independent N(0, 1) draws, Cov[L @ z] = L @ I @ L.T = cov_q. Thus L @ z
        # has the desired volatilities and correlations. Positive variances and
        # correlations strictly inside (-1, 1) keep the matrix positive definite.
        cholesky_l[idx] = np.linalg.cholesky(cov_q)

    return mu_q, cholesky_l


def generate_macro_returns(
    histories: npt.NDArray[np.int8],
    regimes: list[RegimeParams],
    seed: SeedLike | None = None,
) -> npt.NDArray[np.float32]:
    """Generate quarterly macro log-returns of shape (scenarios, steps, 3).

    Conditional on the phase history, shocks are independent across quarters and
    correlated across assets. Regime persistence supplies the time dependence;
    the output remains in log-return space for the portfolio-layer boundary.
    """
    mu_q, cholesky_l = _build_regime_arrays(regimes)
    # Tuple unpacking reads the two axes of the (S, T) phase-history array.
    num_scenarios, num_steps = histories.shape

    rng = np.random.default_rng(seed)
    # Draw independent standard normal shocks Z ~ N(0, 1) in one vectorized call.
    # Axes are (scenario S, time T, asset A), so the shape is (S, T, A).
    z = rng.standard_normal((num_scenarios, num_steps, NUM_ASSETS))

    # Advanced (fancy) indexing uses each integer in histories (S, T) to gather
    # from axis 0 of the parameter arrays. A scalar regime ID selects a whole
    # vector/matrix, so the results have shapes (S, T, A) and (S, T, A, A).
    # This replaces every phase ID with its parameters without nested Python loops.
    mu_selected = mu_q[histories]
    l_selected = cholesky_l[histories]

    # Batched matrix-vector multiplication: for every (s, t), compute L[s, t] @ z[s, t].
    # In 'stij,stj->sti', s=scenario, t=time, i=output asset, and j=input asset.
    # Labels s and t align the batches; j is summed because it is omitted after '->'.
    # Explicitly, output[s, t, i] = sum_j L[s, t, i, j] * z[s, t, j].
    shocks = np.einsum("stij,stj->sti", l_selected, z)

    # Both operands have shape (S, T, A), so addition is element-wise: conditional
    # drift plus a zero-mean correlated shock. The math above uses float64; astype
    # then stores float32, halving memory for large Monte Carlo return tensors.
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
    # Stack the rows into a 2-D float64 matrix. Rows represent the current phase
    # and columns the next phase, matching cumsum(axis=1) in PhaseSimulator.
    return np.array(rows, dtype=np.float64)


@dataclass(frozen=True)
class MacroSimulationResult:
    """Phase histories and log-returns of one macro run, consistent by construction.

    Keeping both arrays together supports regime-conditional analysis and prevents
    accidentally combining histories and returns from different simulation runs.
    """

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
    log-returns. This hierarchical design first samples the economic regime and
    then samples asset returns conditional on that regime. The market layer knows
    nothing about capital, contributions, or strategies, so later layers can reuse
    exactly the same market tensor.

    The regime chain and the return shocks draw from independent child seeds
    spawned from ``seed``, so the two random streams never share a bit-generator
    state. The same integer seed reproduces the complete run.

    Returns:
        A :class:`MacroSimulationResult` with the phase histories of shape
        (num_scenarios, num_quarters) and the float32 log-return tensor of shape
        (num_scenarios, num_quarters, 3) with assets ordered (stocks, bonds, cash),
        independent of capital or strategy.
    """
    if num_scenarios < 1 or num_quarters < 1:
        raise ValueError("num_scenarios and num_quarters must both be >= 1.")
    # Keep calibrated values in TOML so scenarios are reproducible and can change
    # without editing the numerical implementation.
    regimes = load_regime_params(config_path)
    if transition_matrix is None:
        transition_matrix = load_transition_matrix(config_path)

    # SeedSequence.spawn(2) derives two child sequences from one master seed.
    # They reproduce deterministically together but drive separate Generator
    # streams: phase uniforms and return normals do not consume each other's draws.
    phase_seed, returns_seed = np.random.SeedSequence(seed).spawn(2)

    # Hierarchical simulation: phase history first, conditional returns second.
    histories = PhaseSimulator(transition_matrix).simulate(
        num_steps=num_quarters,
        num_scenarios=num_scenarios,
        initial_phase=initial_phase,
        seed=phase_seed,
    )
    returns = generate_macro_returns(histories, regimes, seed=returns_seed)
    return MacroSimulationResult(histories=histories, returns=returns)
