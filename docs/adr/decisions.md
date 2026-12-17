# Architecture Decision Records (ADR)

Single-file ADR log. Append new entries at the bottom with the next sequential number.
Keep entries short: **Decision**, **Why**, **Constraint** (rules that follow from it).
Plans in `docs/work/plans/` promote lasting decisions here.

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
- **Constraint:** Configs must state annualized real values for μ/α/σ and per-quarter values for factor loadings γ; the market generator must return log-returns, the conversion happens in exactly one place.
