# Architecture Overview

High-level design of the Monte Carlo market simulation. This document describes the
**shape** of the system; exact parameter values and intervals live in the scenario
configs under `configs/` and are not duplicated here.

> **Purpose:** educational and recreational only. Simulated paths are a statistical
> stress test, **not a forecast**. See the README disclaimer.

## Guiding principles

- **Maximum learning value at manageable complexity** — every modeling choice is
  made for insight, not for predictive accuracy.
- **All returns are real (inflation-adjusted)** and generated as **log-returns**
  (never below -100 %), converted to simple returns only at the portfolio boundary.
- **Quarterly time step** (Δt = 0.25): 30 years = 120 steps — enough to capture
  intra-year drawdowns and volatility clustering, cheap enough for 10,000 traces.

Practical lessons behind these principles are collected in
[`learnings.md`](learnings.md).

## Three decoupled layers

```text
┌─────────────────┐    ┌──────────────────────────┐    ┌─────────────────┐
│  Market         │    │  Portfolio &             │    │  Evaluation     │
│  generator      │───▶│  strategy engine         │───▶│  layer          │
│                 │    │                          │    │                 │
│ 3D return tensor│    │ initial capital,         │    │ full scenario   │
│ [traces, qtrs,  │    │ quarter-end cash flows,  │    │ distributions:  │
│  assets]        │    │ target allocation,       │    │ median + 10th/  │
│ independent of  │    │ buy-hold / hard rebal.   │    │ 25th percentile │
│ capital/strategy│    │                          │    │                 │
└─────────────────┘    └──────────────────────────┘    └─────────────────┘
```

1. **Market generator** — produces the return tensor `[traces, quarters, assets]`
   completely independently of capital or strategy. Hierarchical, per trace:
   - **Macro core:** a 3-regime Markov chain (normal / deflation crash / rate shock)
     with regime-dependent means, covariance (Cholesky) and stock–bond correlation —
     drawdowns emerge organically from drift and regime persistence.
   - **Latent theme factors:** independent mean-reverting AR(1) factors producing
     organic multi-year cycles.
   - **Archetypes & individual stocks:** each archetype loads on the simulated world
     market, the rate-shock regime and the theme factors; each synthetic individual
     stock adds idiosyncratic noise and rare thesis-break jumps.
2. **Portfolio & strategy engine** — V1 applies initial capital, quarter-end cash flows,
   and target allocations with buy-and-hold or hard quarterly rebalancing. Positive
   buy-and-hold flows follow target weights; withdrawals are proportional to drifted
   holdings. Hard rebalancing restores target weights after each flow. Withdrawal ruin
   is permanent and cannot produce negative holdings.
3. **Evaluation layer** — V1 computes full scenario distributions, terminal wealth and
   multiples, TWR CAGR (N/A for withdrawals), raw-wealth max drawdown, ruin, cash-flow-sufficiency, and
   stocks/bonds sale volumes at configured evaluation years. Time-under-water, IRR/MWR,
   costs, and threshold rebalancing remain future extensions.

### V1 interfaces and report

- `generate_market_tensor` returns log returns `[scenarios, quarters, 3]` in asset order
  `(stocks, bonds, cash)`; `run_portfolio` converts them to growth factors only at this
  boundary and returns post-flow wealth `[N, T]`, pre-flow TWR factors `[N, T]`, sale
  volumes `[N, T, 3]`, sufficiency flags `[N, T]`, and a five-path post-trade audit.
- `evaluate_portfolio` retains scenario-level distributions and Polars summaries for
  terminal wealth, multiples, drawdown, ruin, and rebalancing metrics.
- The static Kelly/Merton baseline uses stationary config-derived moments; it is a
  one-period approximation, not a regime-dynamic optimum. Raw-wealth drawdown includes
  cash-flow effects and is labeled accordingly in the HTML report.
- `explore/portfolio_report.py` compares the configured allocations in hard rebalancing
  across the configured cashflow cases. It renders one sorted final comparison with
  first/full inflow-only metrics, collapsible intermediate years, wealth fan charts with
  shared Y scales and q05/q95 paths, and median/q10 overlays. Buy-and-hold remains an
  engine capability covered by engine tests, not a default-report mode.

## Asset universe

- **Macro core:** MSCI World, government bonds (learning object for the changing
  stock–bond correlation), cash (risk-free anchor for excess return / Kelly).
- **Quality core:** six archetypes (stable infrastructure, defensive healthcare,
  digital tolls, tech industry, brands, financial tolls/wildcard).
- **Comparison segments:** contrast groups for strategy validation (large-cap tech,
  chip cycles, "melting ice cubes", unprofitable SaaS).

## Validation before strategy testing

The market generator must be calibrated against historical plausibility corridors
over ~10,000 traces (e.g. 30 years) before any allocation strategy is tested: regime
shares, MSCI World CAGR/volatility/drawdown corridors, regime-dependent stock–bond
correlation, archetype plausibility, and individual-stock dispersion. An external
benchmark is block-bootstrapping historical 4-quarter blocks from real market data.

## Roadmap

1. **Stage 1:** macro baseline (Markov regimes) + sanity checks on world/bonds/cash — implemented.
2. **Stage 2:** theme factors + all archetypes incl. category plausibility checks.
3. **Portfolio V1:** capital, savings/withdrawals, buy-and-hold, hard rebalancing,
   evaluation, static Kelly baseline, and focused time-series report — implemented.
   Advanced cashflow strategies and rolling Kelly remain future work.
4. **Stage 4:** individual-stock ensembles & friction penalties.

## Open design questions

- Rolling estimated Kelly parameters versus the static config-derived V1 baseline.
- Threshold rebalancing bands, transaction-cost proxies, and tax treatment.
