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

## Three decoupled layers

```text
┌─────────────────┐    ┌──────────────────────────┐    ┌─────────────────┐
│  Market         │    │  Portfolio &             │    │  Evaluation     │
│  generator      │───▶│  strategy engine         │───▶│  layer          │
│                 │    │                          │    │                 │
│ 3D return tensor│    │ initial capital,         │    │ metrics over    │
│ [traces, qtrs,  │    │ quarterly savings plan,  │    │ all traces:     │
│  assets]        │    │ target allocation,       │    │ median + 10th/  │
│ independent of  │    │ penalties (optional)     │    │ 25th percentile │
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
2. **Portfolio & strategy engine** — applies initial capital, quarterly savings plan,
   target allocation (buy-and-hold, rebalancing, half-Kelly, cashflow rebalancing) and
   optional flat rebalancing penalties to the generated paths.
3. **Evaluation layer** — computes core metrics across all traces (median plus 10th
   and 25th percentile): real CAGR and final wealth, max drawdown, time-under-water,
   cashflow-rebalancing ratio, annual turnover.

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

1. **Stage 1:** macro baseline (Markov regimes) + sanity checks on world/bonds/cash.
2. **Stage 2:** theme factors + all archetypes incl. category plausibility checks.
3. **Stage 3:** portfolio engine & strategies (capital, savings plan, cashflow
   rebalancing, full rebalancing, half-Kelly).
4. **Stage 4:** individual-stock ensembles & friction penalties.

## Open design questions

- Exact data structure of the interface between market generator and portfolio engine.
- Half-Kelly definition: Kelly on the *true* simulation parameters (theoretical optimum)
  vs. *rolling estimated* parameters (realistic estimation-error risk).
- Rebalancing rules: thresholds (e.g. ±5 % bands) vs. fixed periodic dates, and
  cashflow allocation logic.
