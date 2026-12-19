"""Static Kelly/Merton allocation baseline from Stage-1 regime parameters.

The stationary mixture is a one-period approximation: it does not optimize the
regime-switching dynamics or estimation error. Cash is treated as risk-free at its
stationary mean return for this baseline, while the portfolio engine retains the
simulated cash returns.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from src.simulation.market import RegimeParams, annual_simple_to_quarterly_log


@dataclass(frozen=True)
class MarketMoments:
    mean: npt.NDArray[np.float64]
    covariance: npt.NDArray[np.float64]
    risk_free_rate: float
    regime_probabilities: npt.NDArray[np.float64]


@dataclass(frozen=True)
class KellyAllocation:
    gamma: float
    weights: tuple[float, float, float]
    utility: float


def stationary_regime_probabilities(
    transition_matrix: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Solve the stationary distribution of a finite Markov chain."""
    matrix = np.asarray(transition_matrix, dtype=np.float64)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or np.any(matrix < 0.0)
        or not np.allclose(matrix.sum(axis=1), 1.0)
    ):
        raise ValueError("transition_matrix must be a nonnegative stochastic matrix.")
    system = matrix.T - np.eye(matrix.shape[0])
    system[-1, :] = 1.0
    target = np.zeros(matrix.shape[0])
    target[-1] = 1.0
    try:
        probabilities = np.linalg.solve(system, target)
    except np.linalg.LinAlgError as error:
        raise ValueError("transition_matrix has no unique stationary distribution.") from error
    if np.any(probabilities < -1e-12) or not np.isclose(probabilities.sum(), 1.0):
        raise ValueError("transition_matrix has no valid stationary distribution.")
    return np.clip(probabilities, 0.0, 1.0)


def regime_simple_moments(
    params: RegimeParams,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Convert one regime's lognormal parameters to quarterly simple moments."""
    mu_log, sigma_log = annual_simple_to_quarterly_log(params.mu_annual, params.sigma_annual)
    correlation = np.eye(3)
    correlation[0, 1] = params.corr_stocks_bonds
    correlation[1, 0] = params.corr_stocks_bonds
    covariance_log = np.outer(sigma_log, sigma_log) * correlation
    expected_growth = np.exp(mu_log + 0.5 * np.diag(covariance_log))
    mean = expected_growth - 1.0
    covariance = expected_growth[:, None] * expected_growth[None, :] * np.expm1(covariance_log)
    return mean, covariance


def stationary_simple_moments(
    regimes: list[RegimeParams], transition_matrix: npt.NDArray[np.float64]
) -> MarketMoments:
    """Mix regime moments, including variance from changing conditional means."""
    if not regimes or len(regimes) != transition_matrix.shape[0]:
        raise ValueError("regimes and transition_matrix must have matching sizes.")
    probabilities = stationary_regime_probabilities(transition_matrix)
    moments = [regime_simple_moments(params) for params in regimes]
    means = np.stack([moment[0] for moment in moments])
    covariances = np.stack([moment[1] for moment in moments])
    mean = np.sum(probabilities[:, None] * means, axis=0)
    centered_means = means - mean[None, :]
    covariance = np.sum(
        probabilities[:, None, None]
        * (covariances + centered_means[:, :, None] * centered_means[:, None, :]),
        axis=0,
    )
    return MarketMoments(
        mean=mean,
        covariance=covariance,
        risk_free_rate=float(mean[2]),
        regime_probabilities=probabilities,
    )


def _utility(
    weights: npt.NDArray[np.float64],
    excess_mean: npt.NDArray[np.float64],
    covariance: npt.NDArray[np.float64],
    risk_free_rate: float,
    gamma: float,
) -> float:
    return float(
        risk_free_rate + weights @ excess_mean - 0.5 * gamma * weights @ covariance @ weights
    )


def _axis_weight(excess: float, variance: float) -> float:
    if variance <= 0.0:
        return float(excess > 0.0)
    return float(np.clip(excess / variance, 0.0, 1.0))


def optimize_merton_weights(moments: MarketMoments, gamma: float) -> KellyAllocation:
    """Solve the two-risky-asset concave quadratic problem by active sets."""
    if not np.isfinite(gamma) or gamma <= 0.0:
        raise ValueError("gamma must be finite and > 0.")
    excess_mean = moments.mean[:2] - moments.risk_free_rate
    covariance = moments.covariance[:2, :2]
    scaled_covariance = gamma * covariance

    candidates = [
        np.array([0.0, 0.0]),
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
    ]
    try:
        candidates.insert(0, np.linalg.solve(scaled_covariance, excess_mean))
    except np.linalg.LinAlgError:
        pass

    stocks_only = _axis_weight(excess_mean[0], scaled_covariance[0, 0])
    bonds_only = _axis_weight(excess_mean[1], scaled_covariance[1, 1])
    candidates.extend([np.array([stocks_only, 0.0]), np.array([0.0, bonds_only])])

    difference_variance = covariance[0, 0] + covariance[1, 1] - 2.0 * covariance[0, 1]
    if difference_variance > 0.0:
        stocks_sum = (
            (excess_mean[0] - excess_mean[1]) / gamma + covariance[1, 1] - covariance[0, 1]
        ) / difference_variance
        stocks_sum = float(np.clip(stocks_sum, 0.0, 1.0))
        candidates.append(np.array([stocks_sum, 1.0 - stocks_sum]))

    feasible = [
        candidate
        for candidate in candidates
        if np.all(candidate >= -1e-12) and candidate.sum() <= 1.0 + 1e-12
    ]
    if not feasible:
        raise ValueError("Kelly optimization has no feasible allocation.")
    best = max(
        feasible,
        key=lambda candidate: _utility(
            candidate, excess_mean, covariance, moments.risk_free_rate, gamma
        ),
    )
    best = np.clip(best, 0.0, 1.0)
    if best.sum() > 1.0:
        best = best / best.sum()
    cash = max(0.0, float(1.0 - best.sum()))
    weights = (float(best[0]), float(best[1]), cash)
    return KellyAllocation(
        gamma=gamma,
        weights=weights,
        utility=_utility(best, excess_mean, covariance, moments.risk_free_rate, gamma),
    )


def kelly_allocations(moments: MarketMoments, gammas: tuple[float, ...]) -> list[KellyAllocation]:
    if not gammas:
        raise ValueError("gammas must be nonempty.")
    return [optimize_merton_weights(moments, gamma) for gamma in gammas]
