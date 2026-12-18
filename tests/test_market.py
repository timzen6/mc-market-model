"""Tests for the stage-1 market generator: regime Markov chain and macro log-returns."""

from pathlib import Path

import numpy as np
import pytest

from src.simulation.market import (
    DEFAULT_MACRO_CONFIG,
    NUM_ASSETS,
    MacroSimulationResult,
    MarketPhase,
    PhaseSimulator,
    RegimeParams,
    _build_regime_arrays,
    annual_simple_to_quarterly_log,
    generate_macro_returns,
    generate_market_tensor,
    load_regime_params,
    load_transition_matrix,
)

# Synthetic regime parameters for the math tests (independent of the repo config).
NORMAL = RegimeParams(
    mu_annual=(0.12, 0.02, 0.003),
    sigma_annual=(0.15, 0.05, 0.008),
    corr_stocks_bonds=-0.2,
)
CRASH = RegimeParams(
    mu_annual=(-0.20, 0.10, 0.0),
    sigma_annual=(0.35, 0.08, 0.005),
    corr_stocks_bonds=-0.6,
)
RATE_HIKE = RegimeParams(
    mu_annual=(-0.08, -0.15, 0.0075),
    sigma_annual=(0.25, 0.10, 0.005),
    corr_stocks_bonds=0.7,
)
REGIMES = [NORMAL, CRASH, RATE_HIKE]

TRANSITION = load_transition_matrix(DEFAULT_MACRO_CONFIG)

INLINE_CONFIG = """\
[[regimes]]
name = "NORMAL"
mu_annual = [0.12, 0.02, 0.003]
sigma_annual = [0.15, 0.05, 0.008]
corr_stocks_bonds = -0.2

[[regimes]]
name = "DEFLATION"
mu_annual = [-0.20, 0.10, 0.0]
sigma_annual = [0.35, 0.08, 0.005]
corr_stocks_bonds = -0.6

[[regimes]]
name = "RATE_HIKE"
mu_annual = [-0.08, -0.15, 0.0075]
sigma_annual = [0.25, 0.10, 0.005]
corr_stocks_bonds = 0.7

[transition]
NORMAL = [0.95, 0.03, 0.02]
DEFLATION = [0.25, 0.75, 0.0]
RATE_HIKE = [0.25, 0.0, 0.75]
"""


def test_phase_simulator_output_is_valid_and_reproducible() -> None:
    simulator = PhaseSimulator(TRANSITION)
    first = simulator.simulate(num_steps=120, num_scenarios=50, seed=7)
    second = simulator.simulate(num_steps=120, num_scenarios=50, seed=7)
    assert first.shape == (50, 120)
    assert first.dtype == np.int8
    assert set(np.unique(first)) <= {int(phase) for phase in MarketPhase}
    assert np.array_equal(first, second)


def test_phase_simulator_rejects_invalid_matrix() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        PhaseSimulator(np.array([[0.5, 0.6], [0.5, 0.5]], dtype=np.float64))


def test_annual_simple_to_quarterly_log_matches_lognormal_conversion() -> None:
    """Hardcoded reference values for the lognormal moment matching (dt = 0.25)."""
    mu_q, sigma_q = annual_simple_to_quarterly_log(NORMAL.mu_annual, NORMAL.sigma_annual)
    np.testing.assert_allclose(mu_q, [0.0256816463, 0.0046413314, 0.0007408893], atol=1e-9)
    np.testing.assert_allclose(sigma_q, [0.0728083098, 0.0248726921, 0.0039969896], atol=1e-9)
    # The Jensen correction must be present: log drift < ln(1 + mu) / 4 for sigma > 0.
    assert np.all(mu_q < np.log1p(np.array(NORMAL.mu_annual)) / 4.0)


def test_annual_simple_to_quarterly_log_rejects_impossible_mu() -> None:
    with pytest.raises(ValueError, match="-100%"):
        annual_simple_to_quarterly_log((-1.5, 0.0, 0.0), (0.1, 0.0, 0.0))


def test_regime_params_rejects_zero_or_negative_sigma() -> None:
    """Zero variance would make the covariance singular -> cryptic Cholesky error."""
    with pytest.raises(ValueError, match="sigma_annual"):
        RegimeParams(
            mu_annual=(0.1, 0.02, 0.0), sigma_annual=(0.15, 0.05, 0.0), corr_stocks_bonds=0.0
        )


def test_regime_params_rejects_extreme_correlation() -> None:
    """|corr| >= 1 also makes the covariance matrix singular."""
    with pytest.raises(ValueError, match="corr_stocks_bonds"):
        RegimeParams(
            mu_annual=(0.1, 0.02, 0.0), sigma_annual=(0.15, 0.05, 0.01), corr_stocks_bonds=1.0
        )


def test_build_regime_arrays_converts_to_log_and_reconstructs_cov() -> None:
    mu_q, cholesky_l = _build_regime_arrays(REGIMES)
    assert mu_q.shape == (len(REGIMES), NUM_ASSETS)
    assert cholesky_l.shape == (len(REGIMES), NUM_ASSETS, NUM_ASSETS)
    # Drift comes from the simple->log conversion, not from naive scaling.
    expected_mu_q, expected_sigma_q = annual_simple_to_quarterly_log(
        NORMAL.mu_annual, NORMAL.sigma_annual
    )
    np.testing.assert_allclose(mu_q[0], expected_mu_q, atol=1e-12)
    # L @ L.T must reconstruct the quarterly covariance, incl. the regime-dependent
    # stock-bond correlation.
    corr = np.eye(NUM_ASSETS)
    corr[0, 1] = corr[1, 0] = NORMAL.corr_stocks_bonds
    cov_q = np.outer(expected_sigma_q, expected_sigma_q) * corr
    np.testing.assert_allclose(cholesky_l[0] @ cholesky_l[0].T, cov_q, atol=1e-12)
    # Cash stays uncorrelated: the last row of L has only its diagonal entry.
    assert cholesky_l[0][2, 0] == 0.0
    assert cholesky_l[0][2, 1] == 0.0


def test_generate_macro_returns_shape_dtype_and_seed() -> None:
    histories = PhaseSimulator(TRANSITION).simulate(num_steps=16, num_scenarios=8, seed=42)
    out_same = generate_macro_returns(histories, REGIMES, seed=42)
    out_other = generate_macro_returns(histories, REGIMES, seed=43)
    assert out_same.shape == (8, 16, NUM_ASSETS)
    assert out_same.dtype == np.float32
    assert np.array_equal(out_same, generate_macro_returns(histories, REGIMES, seed=42))
    assert not np.array_equal(out_same, out_other)


def test_generate_macro_returns_zero_volatility_equals_regime_drift() -> None:
    """With (near-)zero sigma the output must equal the per-step regime drift."""
    tiny_vol = [
        RegimeParams(mu_annual=r.mu_annual, sigma_annual=(1e-9, 1e-9, 1e-9), corr_stocks_bonds=0.0)
        for r in REGIMES
    ]
    histories = np.array([[0, 0, 1, 2], [2, 2, 1, 0]], dtype=np.int8)
    out = generate_macro_returns(histories, tiny_vol, seed=1)
    mu_q, _ = _build_regime_arrays(tiny_vol)
    np.testing.assert_allclose(out, mu_q[histories].astype(np.float32), atol=1e-6, rtol=0)


def test_generate_macro_returns_moments_match_single_regime() -> None:
    """Over many samples in one regime, sample mean and covariance match the quarterly params."""
    histories = np.zeros((20_000, 4), dtype=np.int8)  # all NORMAL
    out = generate_macro_returns(histories, [NORMAL], seed=123).astype(np.float64)
    flat = out.reshape(-1, NUM_ASSETS)

    mu_q, sigma_q = annual_simple_to_quarterly_log(NORMAL.mu_annual, NORMAL.sigma_annual)
    np.testing.assert_allclose(flat.mean(axis=0), mu_q, atol=5e-3)

    corr = np.eye(NUM_ASSETS)
    corr[0, 1] = corr[1, 0] = NORMAL.corr_stocks_bonds
    expected_cov = np.outer(sigma_q, sigma_q) * corr
    np.testing.assert_allclose(np.cov(flat.T), expected_cov, atol=2e-3)
    sample_corr = np.corrcoef(flat[:, 0], flat[:, 1])[0, 1]
    assert abs(sample_corr - NORMAL.corr_stocks_bonds) < 0.02


def test_generate_macro_returns_regime_changes_drift() -> None:
    """The same seed under a different regime shifts the mean by the drift difference."""
    histories_normal = np.zeros((20_000, 2), dtype=np.int8)
    histories_shock = np.full((20_000, 2), MarketPhase.RATE_HIKE, dtype=np.int8)
    mean_normal = generate_macro_returns(histories_normal, REGIMES, seed=5).astype(np.float64)
    mean_shock = generate_macro_returns(histories_shock, REGIMES, seed=5).astype(np.float64)
    mu_q, _ = _build_regime_arrays(REGIMES)
    np.testing.assert_allclose(
        mean_shock.mean(axis=(0, 1)) - mean_normal.mean(axis=(0, 1)),
        mu_q[int(MarketPhase.RATE_HIKE)] - mu_q[int(MarketPhase.NORMAL)],
        atol=5e-3,
    )


def test_load_regime_params_from_repo_config_structure_and_invariants() -> None:
    """Repo config: check structure and invariants, not exact calibrated values."""
    regimes = load_regime_params(DEFAULT_MACRO_CONFIG)
    assert len(regimes) == len(MarketPhase)
    for regime in regimes:
        assert all(mu > -1.0 for mu in regime.mu_annual)
        assert all(sigma > 0.0 for sigma in regime.sigma_annual)
        assert -1.0 < regime.corr_stocks_bonds < 1.0


def test_load_regime_params_and_transition_matrix_from_inline_config(tmp_path: Path) -> None:
    """Exact values are tested against a small inline config, not the repo TOML."""
    config = tmp_path / "inline.toml"
    config.write_text(INLINE_CONFIG)
    assert load_regime_params(config) == REGIMES
    np.testing.assert_allclose(
        load_transition_matrix(config),
        [[0.95, 0.03, 0.02], [0.25, 0.75, 0.0], [0.25, 0.0, 0.75]],
    )


def test_load_transition_matrix_from_repo_config_is_stochastic_matrix() -> None:
    matrix = load_transition_matrix(DEFAULT_MACRO_CONFIG)
    assert matrix.shape == (len(MarketPhase), len(MarketPhase))
    assert (matrix >= 0.0).all()
    assert np.allclose(matrix.sum(axis=1), 1.0)


def test_load_transition_matrix_rejects_wrong_order(tmp_path: Path) -> None:
    bad_config = tmp_path / "bad.toml"
    bad_config.write_text("[transition]\nDEFLATION = [0.25, 0.75, 0.0]\n")
    with pytest.raises(ValueError, match="MarketPhase order"):
        load_transition_matrix(bad_config)


def test_generate_market_tensor_returns_histories_and_returns() -> None:
    result = generate_market_tensor(num_scenarios=16, num_quarters=40, seed=99)
    assert isinstance(result, MacroSimulationResult)
    assert result.histories.shape == (16, 40)
    assert result.histories.dtype == np.int8
    assert result.returns.shape == (16, 40, NUM_ASSETS)
    assert result.returns.dtype == np.float32
    again = generate_market_tensor(num_scenarios=16, num_quarters=40, seed=99)
    assert np.array_equal(result.histories, again.histories)
    assert np.array_equal(result.returns, again.returns)
    other = generate_market_tensor(num_scenarios=16, num_quarters=40, seed=100)
    assert not np.array_equal(result.returns, other.returns)


def test_generate_market_tensor_matches_manual_pipeline_with_spawned_seeds() -> None:
    """The high-level call must equal config load + PhaseSimulator + generate_macro_returns,
    with independent child seeds for the two random streams."""
    seed = 7
    phase_seed, returns_seed = np.random.SeedSequence(seed).spawn(2)
    histories = PhaseSimulator(TRANSITION).simulate(num_steps=24, num_scenarios=8, seed=phase_seed)
    regimes = load_regime_params(DEFAULT_MACRO_CONFIG)
    expected_returns = generate_macro_returns(histories, regimes, seed=returns_seed)
    result = generate_market_tensor(8, 24, seed=seed)
    assert np.array_equal(result.histories, histories)
    assert np.array_equal(result.returns, expected_returns)


def test_generate_market_tensor_does_not_reuse_seed_for_both_streams() -> None:
    """The phase chain must not run on the same bit-generator state as the return shocks."""
    seed = 7
    result = generate_market_tensor(8, 24, seed=seed)
    naive_histories = PhaseSimulator(TRANSITION).simulate(num_steps=24, num_scenarios=8, seed=seed)
    assert not np.array_equal(result.histories, naive_histories)


def test_generate_market_tensor_rejects_empty_request() -> None:
    with pytest.raises(ValueError, match=">= 1"):
        generate_market_tensor(num_scenarios=0, num_quarters=120, seed=1)


def test_load_regime_params_rejects_wrong_order(tmp_path: Path) -> None:
    bad_config = tmp_path / "bad.toml"
    bad_config.write_text(
        '[[regimes]]\nname = "DEFLATION"\nmu_annual = [0.0, 0.0, 0.0]\n'
        "sigma_annual = [0.1, 0.1, 0.01]\ncorr_stocks_bonds = 0.0\n"
    )
    with pytest.raises(ValueError, match="MarketPhase order"):
        load_regime_params(bad_config)
