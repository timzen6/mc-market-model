# Architecture Decision Records (ADR)

Single-file ADR log. Append new entries at the bottom with the next sequential number.
Keep entries short: **Decision**, **Why**, **Constraint** (rules that follow from it).
Plans in `docs/work/plans/` promote lasting decisions here. Cross-cutting engineering
and report lessons are collected in [`../learnings.md`](../learnings.md).

## 001. Atomic Writes for Local Data in `data/`

- **Decision:** All file writes go to a `.tmp` file first and are then renamed to the target path; local data lives in `data/` (gitignored except `.gitkeep`).
- **Why:** Prevents corrupted/half-written files on crashes; keeps `data/` out of git while remaining a simple local store.
- **Constraint:** Always use `pathlib.Path` and the write-tmp-then-rename pattern — no direct writes to final paths.

## 002. <Decision Title>

- **Decision:** <what was decided>
- **Why:** <motivation>
- **Constraint:** <limitations / rules that follow>

## 003. Educational Purpose Only — Simulation Is a Stress Test, Not a Forecast

- **Decision:** The project is for educational and recreational purposes only. Generated market paths are a statistical stress test for learning about allocation and rebalancing strategies, never a point forecast. This disclaimer is stated in the README and in `docs/architecture.md`.
- **Why:** Monte Carlo output is often misread as prediction; the project's value is understanding strategy behavior under realistic conditions, not forecasting prices.
- **Constraint:** No output, doc, or UI may be framed as investment advice or a price prediction. All user-facing text must keep the educational disclaimer.

## 004. Quarterly Time Step, Real Log-Returns

- **Decision:** Simulate with a quarterly time step (Δt = 0.25). All μ/σ parameters are annualized and real (inflation-adjusted); returns are generated as log-returns and converted to simple returns only at the portfolio-engine boundary.
- **Why:** Quarterly steps capture intra-year drawdowns and volatility clustering at negligible compute cost (30 years = 120 steps); log-returns cannot fall below -100 %; real terms avoid a separate inflation model.
- **Constraint:** Configs must state annualized real values in simple-return space for μ/σ (expected arithmetic simple return and its volatility) and per-quarter values for factor loadings γ; the market generator converts μ/σ to log space exactly once (lognormal moment matching, `annual_simple_to_quarterly_log`), returns log-returns, and the conversion back to simple returns happens only at the portfolio-engine boundary.

## 005. Stage-1 Macro Core: Regime Parameters in TOML Config, Correlated Shocks via Cholesky

- **Decision:** The macro core pairs the 3-regime Markov chain (`PhaseSimulator`) with `generate_macro_returns`, which maps each regime to a quarterly log-drift and a Cholesky factor of the quarterly log-covariance and applies them per (trace, quarter) via fancy indexing. Regime μ/σ/correlation values and the transition matrix (`[transition]`, rows in `MarketPhase` order) live only in `configs/macro_baseline.toml` (ordered by `MarketPhase`) and are quoted in simple-return space; `annual_simple_to_quarterly_log` converts them to quarterly log space via lognormal moment matching (g = (1+μ)^0.25, σ_log_q = √(ln(1 + (σ/2)²/g²)), μ_log_q = ln(g) − σ_log_q²/2). Cash is uncorrelated with stocks and bonds; stock–bond correlation is regime-dependent. `generate_market_tensor` spawns independent child seeds (`SeedSequence.spawn(2)`) for the regime chain and the return shocks, and returns both as one `MacroSimulationResult` so histories and returns can never desync.
- **Why:** Keeps all parameter values reproducible in configs (never hardcoded), makes the return tensor `[traces, quarters, 3]` in `float32` independent of capital/strategy, lets drawdowns emerge organically from drift plus regime persistence, and avoids hidden correlation between regime switches and return shocks that a shared seed would create.
- **Constraint:** `load_regime_params` and `load_transition_matrix` must reject configs whose regime order does not match `MarketPhase`; `RegimeParams` must reject σ ≤ 0 and |ρ| ≥ 1 (both make the covariance singular, so Cholesky is undefined); the macro tensor stays log-returns in `float32` until the portfolio-engine boundary.

## 006. Quarter-End Portfolio Cash Flows and Raw-Wealth Drawdown

- **Decision:** V1 initializes holdings at target weights, applies market growth before each quarter-end cash flow, and stores post-flow wealth. Buy-and-hold allocates positive flows by target weights and withdraws proportionally to drifted holdings; hard rebalancing restores target weights after the flow. Withdrawal ruin zeroes holdings permanently. Max drawdown uses raw post-flow wealth with start capital as the initial peak.
- **Why:** Explicit timing makes hand-calculated audits and TWR factors reproducible, while raw-wealth drawdown matches the requested investor-wealth perspective.
- **Constraint:** TWR factors are measured before the current flow and use a neutral factor after ruin; reported TWR CAGR is N/A for withdrawals because those neutral factors would distort it. Reports must label raw drawdown as cash-flow-affected. Wealth multiples are defined only for nonnegative flows, and the cash-flow-sufficiency ratio is reported only for hard rebalancing with positive inflow.

## 007. Static Config-Derived Kelly/Merton Baseline

- **Decision:** The V1 guesser solves the stationary regime distribution from the Stage-1 transition matrix, derives quarterly simple-return moments from TOML parameters including between-regime variance, and optimizes stocks/bonds with cash as the residual risk-free asset at its stationary mean return. Gammas and constraints live in config/code contracts rather than fitted sample moments.
- **Why:** A config-derived baseline is independent of the simulated sample and provides a clear learning reference alongside the fixed-strategy time-series comparisons.
- **Constraint:** This is a one-period approximation, not a regime-dynamic or rolling-estimation optimum; the portfolio engine still uses simulated cash returns. Every report must state this limitation and the educational stress-test disclaimer.
