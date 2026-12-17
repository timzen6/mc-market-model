"""Tests for the stage-1 market generator: regime Markov chain and macro log-returns."""

import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

from src.simulation.market import (
    DEFAULT_MACRO_CONFIG,
    NUM_ASSETS,
    TRANSITION_MATRIX,
    MarketPhase,
    PhaseSimulator,
    RegimeParams,
    _build_regime_arrays,
    annual_simple_to_quarterly_log,
    config_to_json,
    generate_macro_returns,
    generate_market_tensor,
    load_regime_params,
)

# Must mirror the values in configs/macro_baseline.toml.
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


def test_phase_simulator_output_is_valid_and_reproducible() -> None:
    simulator = PhaseSimulator(TRANSITION_MATRIX)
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
    histories = PhaseSimulator(TRANSITION_MATRIX).simulate(num_steps=16, num_scenarios=8, seed=42)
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


def test_load_regime_params_from_repo_config() -> None:
    regimes = load_regime_params(DEFAULT_MACRO_CONFIG)
    assert regimes == REGIMES


def test_generate_market_tensor_shape_dtype_and_seed() -> None:
    out = generate_market_tensor(num_scenarios=16, num_quarters=40, seed=99)
    assert out.shape == (16, 40, NUM_ASSETS)
    assert out.dtype == np.float32
    assert np.array_equal(out, generate_market_tensor(num_scenarios=16, num_quarters=40, seed=99))
    assert not np.array_equal(
        out, generate_market_tensor(num_scenarios=16, num_quarters=40, seed=100)
    )


def test_generate_market_tensor_matches_manual_pipeline() -> None:
    """The high-level call must equal config load + PhaseSimulator + generate_macro_returns."""
    seed = 7
    histories = PhaseSimulator(TRANSITION_MATRIX).simulate(num_steps=24, num_scenarios=8, seed=seed)
    regimes = load_regime_params(DEFAULT_MACRO_CONFIG)
    expected = generate_macro_returns(histories, regimes, seed=seed)
    assert np.array_equal(generate_market_tensor(8, 24, seed=seed), expected)


def test_generate_market_tensor_rejects_empty_request() -> None:
    with pytest.raises(ValueError, match=">= 1"):
        generate_market_tensor(num_scenarios=0, num_quarters=120, seed=1)


def test_config_to_json_roundtrip_and_atomic_write(tmp_path: Path) -> None:
    text = config_to_json()
    data = json.loads(text)
    with DEFAULT_MACRO_CONFIG.open("rb") as fh:
        assert data == tomllib.load(fh)

    out = tmp_path / "macro_baseline.json"
    assert config_to_json(out_path=out) == text
    assert json.loads(out.read_text()) == data
    assert not (tmp_path / "macro_baseline.json.tmp").exists()  # renamed, not left behind


def test_load_regime_params_rejects_wrong_order(tmp_path: Path) -> None:
    bad_config = tmp_path / "bad.toml"
    bad_config.write_text(
        '[[regimes]]\nname = "DEFLATION"\nmu_annual = [0.0, 0.0, 0.0]\n'
        "sigma_annual = [0.1, 0.1, 0.0]\ncorr_stocks_bonds = 0.0\n"
    )
    with pytest.raises(ValueError, match="MarketPhase order"):
        load_regime_params(bad_config)
