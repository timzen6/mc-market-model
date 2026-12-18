# mc-market-model

A modular **Monte Carlo market simulation for retail investors**, built with
[`uv`](https://docs.astral.sh/uv/) and Python 3.12.

> **Educational & recreational use only.** This project is a learning tool. It does
> **not** provide investment advice, and its simulated market paths are a statistical
> stress test — **not a forecast or prediction** of future prices.

## What it does

The simulator generates statistically plausible market scenarios (never a point
forecast) so that allocation and rebalancing strategies — e.g. static weights,
half-Kelly, cashflow rebalancing — can be tested under realistic conditions and
understood both technically and conceptually.

Guiding principle: **maximum learning value and insight at manageable complexity.**
All returns are modeled directly in **real (inflation-adjusted) terms**.

Key modeling choices (details in [`docs/architecture.md`](docs/architecture.md)):

- **Quarterly time step** (Δt = 0.25): captures intra-year drawdowns and volatility
  clustering while staying computationally cheap (30 years = 120 steps).
- **Configurable cashflows:** initial capital plus an optional quarterly savings plan
  (optional later withdrawals), enabling analysis of the "rebalancing tipping point"
  (when fresh money is no longer enough to rebalance).
- **Three decoupled layers:** market generator → portfolio & strategy engine →
  evaluation, strictly separated.
- **Asset universe:** a macro core (MSCI World, government bonds, cash), a quality
  core of six archetypes, and comparison segments for strategy validation, each
  modeled down to ensembles of synthetic individual stocks.

## Stack

- **Package & dependency management:** `uv` (`pyproject.toml` + `uv.lock`)
- **Python:** 3.12 (see `.python-version`)
- **Simulation core:** NumPy (+ SciPy), vectorized 3D return tensors
  `[traces, quarters, assets]` in `float32`
- **Evaluation & storage:** Polars for percentile aggregations, metrics, Parquet export
- **Configuration:** YAML/TOML scenario configs for reproducible runs
- **Lint & format:** Ruff (`line-length = 100`, rules `E, W, F, I, B, UP, N`)
- **Type checking:** MyPy (`strict = true`)
- **Tests:** Pytest (`tests/`)
- **Task runner:** `just` (see `justfile`)
- **Optional UI:** Streamlit + Plotly (`--extra ui`) for interactive parameter and
  strategy comparisons, MVC skeleton in `src/app/`

## Quickstart

```bash
# Install dependencies (including the optional Streamlit UI)
uv sync --extra ui

# Lint, format check, and type-check
uv run just check

# Run the test suite
uv run just test

# Build the portfolio grid report (compute-intensive baseline config)
uv run python explore/portfolio_report.py --config configs/portfolio_baseline.toml --output data/portfolio_report.html

# Launch the Streamlit app
uv run just app
```

## Layout

- `src/` — package source
  - `src/simulation/` — market generator (regime Markov chain, factors, archetypes)
  - `src/portfolio/` — portfolio engine, evaluation, Kelly baseline, and HTML reporting
  - `src/main.py` — CLI entrypoint (loguru initialized here, once)
  - `src/settings.py` — pydantic-settings configuration
  - `src/app/` — optional Streamlit MVC skeleton: thin page entrypoints like
    `00_Startpage.py`, pure-Python `logic/`, rendering `views/`, extra pages in `pages/`
- `configs/` — scenario/parameter files (YAML/TOML)
- `explore/` — reproducible validation and portfolio HTML report scripts
- `tests/` — Pytest suite
- `data/` — local data files (gitignored except `.gitkeep`)
- `docs/` — documentation: architecture ([`docs/architecture.md`](docs/architecture.md)),
  map & lifecycle rules (`docs/README.md`), living structure reference
  (`docs/structure.md`), ADR log (`docs/adr/decisions.md`)
- `AGENTS.md` — AI agent conventions & rules (loaded via `opencode.jsonc` instructions)

See [`docs/architecture.md`](docs/architecture.md) for the pipeline design and
roadmap, and `AGENTS.md` for project-specific coding guidelines.
