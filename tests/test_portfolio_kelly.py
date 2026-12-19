"""Checks for stationary moments and the constrained Merton allocation solver."""

import numpy as np
import pytest

from src.portfolio.kelly import (
    MarketMoments,
    kelly_allocations,
    optimize_merton_weights,
    regime_simple_moments,
    stationary_regime_probabilities,
    stationary_simple_moments,
)
from src.simulation.market import RegimeParams, annual_simple_to_quarterly_log


def test_stationary_regime_probabilities_match_two_state_reference() -> None:
    transition = np.array([[0.8, 0.2], [0.1, 0.9]])
    probabilities = stationary_regime_probabilities(transition)
    np.testing.assert_allclose(probabilities, [1.0 / 3.0, 2.0 / 3.0])


def test_regime_simple_moments_match_lognormal_reference() -> None:
    params = RegimeParams(
        mu_annual=(0.12, 0.02, 0.003),
        sigma_annual=(0.15, 0.05, 0.008),
        corr_stocks_bonds=-0.2,
    )
    mean, covariance = regime_simple_moments(params)
    mu_log, sigma_log = annual_simple_to_quarterly_log(params.mu_annual, params.sigma_annual)
    expected_growth = (1.0 + np.asarray(params.mu_annual)) ** 0.25

    np.testing.assert_allclose(mean, expected_growth - 1.0)
    np.testing.assert_allclose(mu_log + 0.5 * sigma_log**2, np.log(expected_growth))
    np.testing.assert_allclose(np.diag(covariance), expected_growth**2 * np.expm1(sigma_log**2))
    expected_correlation = np.exp(-0.2 * sigma_log[0] * sigma_log[1]) - 1.0
    assert covariance[0, 1] == pytest.approx(
        expected_growth[0] * expected_growth[1] * expected_correlation
    )


def test_stationary_mixture_includes_between_regime_variance() -> None:
    regimes = [
        RegimeParams((0.12, 0.02, 0.003), (0.01, 0.01, 0.01), 0.0),
        RegimeParams((-0.08, 0.04, 0.003), (0.01, 0.01, 0.01), 0.0),
    ]
    transition = np.array([[0.8, 0.2], [0.1, 0.9]])
    moments = stationary_simple_moments(regimes, transition)
    individual = [regime_simple_moments(regime) for regime in regimes]
    probabilities = np.array([1.0 / 3.0, 2.0 / 3.0])
    expected_mean = sum(
        probability * moment[0]
        for probability, moment in zip(probabilities, individual, strict=True)
    )
    within_variance = sum(
        probability * moment[1][0, 0]
        for probability, moment in zip(probabilities, individual, strict=True)
    )

    np.testing.assert_allclose(moments.mean, expected_mean)
    np.testing.assert_allclose(moments.regime_probabilities, probabilities)
    assert moments.covariance[0, 0] > within_variance
    assert moments.risk_free_rate == pytest.approx(moments.mean[2])


def simple_moments() -> MarketMoments:
    return MarketMoments(
        mean=np.array([0.10, 0.02, 0.01]),
        covariance=np.diag([0.04, 0.01, 0.0001]),
        risk_free_rate=0.01,
        regime_probabilities=np.array([1.0]),
    )


def test_optimizer_handles_interior_and_sum_constraints() -> None:
    defensive = optimize_merton_weights(simple_moments(), gamma=5.0)
    assert defensive.weights == pytest.approx((0.45, 0.20, 0.35))

    full_kelly = optimize_merton_weights(simple_moments(), gamma=1.0)
    assert full_kelly.weights == pytest.approx((1.0, 0.0, 0.0))


def test_optimizer_matches_fine_feasible_grid() -> None:
    moments = simple_moments()
    for gamma in (1.0, 2.0, 3.0, 4.0, 5.0):
        allocation = optimize_merton_weights(moments, gamma)
        grid_utility = -np.inf
        for stocks in np.linspace(0.0, 1.0, 201):
            for bonds in np.linspace(0.0, 1.0 - stocks, 201):
                weights = np.array([stocks, bonds])
                excess = moments.mean[:2] - moments.risk_free_rate
                covariance = moments.covariance[:2, :2]
                utility = (
                    moments.risk_free_rate
                    + weights @ excess
                    - 0.5 * gamma * weights @ covariance @ weights
                )
                grid_utility = max(grid_utility, utility)
        assert allocation.utility >= grid_utility - 1e-12
        assert min(allocation.weights) >= 0.0
        assert sum(allocation.weights) == pytest.approx(1.0)


def test_kelly_allocations_validate_gammas_and_weight_constraints() -> None:
    allocations = kelly_allocations(simple_moments(), (1.0, 2.0, 3.0, 4.0, 5.0))
    assert [allocation.gamma for allocation in allocations] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert all(min(allocation.weights) >= 0.0 for allocation in allocations)
    assert all(sum(allocation.weights) == pytest.approx(1.0) for allocation in allocations)
    with pytest.raises(ValueError, match="gamma"):
        optimize_merton_weights(simple_moments(), 0.0)
    with pytest.raises(ValueError, match="nonempty"):
        kelly_allocations(simple_moments(), ())


def test_optimizer_singular_covariance_falls_back_to_boundaries() -> None:
    moments = MarketMoments(
        mean=np.array([0.10, 0.02, 0.01]),
        covariance=np.zeros((3, 3)),
        risk_free_rate=0.01,
        regime_probabilities=np.array([1.0]),
    )
    allocation = optimize_merton_weights(moments, gamma=1.0)
    assert allocation.weights == pytest.approx((1.0, 0.0, 0.0))
    assert np.isfinite(allocation.utility)


def test_optimizer_renormalizes_tolerance_boundary_without_negative_cash() -> None:
    moments = MarketMoments(
        mean=np.array([0.51, 0.5100000000005, 0.01]),
        covariance=np.diag([1.0, 1.0, 0.0001]),
        risk_free_rate=0.01,
        regime_probabilities=np.array([1.0]),
    )
    allocation = optimize_merton_weights(moments, gamma=1.0)
    assert min(allocation.weights) >= 0.0
    assert allocation.weights[2] == 0.0
    assert sum(allocation.weights) == pytest.approx(1.0)


def test_stationary_probabilities_reject_singular_transition_matrix() -> None:
    with pytest.raises(ValueError, match="no unique stationary distribution"):
        stationary_regime_probabilities(np.eye(2))
