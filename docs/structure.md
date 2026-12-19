# Project Architecture & Structure

Living skeleton of this project. Keep this file in sync with the actual layout when
the structure changes. Project-specific conventions are documented in the
**Project-Specific Rules** section of `AGENTS.md`, the pipeline design in
[`architecture.md`](architecture.md), and significant choices in `adr/decisions.md`.

## Layout

```text
mc-market-model/
├── AGENTS.md                  # AI agent rules (generic conventions + project-specific section)
├── opencode.jsonc             # OpenCode config (JSONC, comments allowed): instructions + permission allowlists
├── .opencode/commands/        # Custom OpenCode slash commands (plan-feature, implement-plan, ship, sync-template)
├── pyproject.toml             # uv project, deps, Ruff/MyPy/Pytest config
├── justfile                   # task runner: just check / just test / just report / just app / just pc
├── configs/                   # scenario & parameter files (YAML/TOML) for reproducible runs
├── src/
│   ├── main.py                # CLI entrypoint (loguru initialized here, once)
│   ├── settings.py            # pydantic-settings configuration (src/settings.py)
│   ├── simulation/            # market generator: regimes, factors, archetypes, stocks
│   ├── portfolio/             # engine, evaluation, Kelly baseline, modular HTML reporting
│   └── app/                   # OPTIONAL Streamlit MVC skeleton — removable in pure-Python projects
│       ├── 00_Startpage.py    #   app entry script (thin)
│       ├── pages/             #   thin controllers: wire logic to views, no calculations
│       ├── logic/             #   pure-Python data/processing layer (no st.* calls)
│       └── views/             #   pure rendering (st.* / Plotly), receives prepared data
├── explore/                   # validation scripts and portfolio_report.py CLI
├── tests/                     # Pytest suite
├── data/                      # local data files (gitignored except .gitkeep)
└── docs/                      # this documentation (see docs/README.md)
```

Report contracts, table preparation, formatting, and orchestration live in
`src/portfolio/report.py`; fan charts and overlays live in `src/portfolio/report_plots.py`.
The standard report uses hard rebalancing, while buy-and-hold remains an engine capability.
Design lessons are collected in [`learnings.md`](learnings.md).

## Core Principles

- **Configuration:** all settings via `pydantic-settings` in `src/settings.py` (env / `.env`).
- **Logging:** `loguru` configured exactly once at the entrypoint; modules only import the logger.
- **Data processing:** Polars eager `DataFrame` with method chaining (pandas only at the I/O boundary).
- **Storage:** all file writes are atomic (write `.tmp` → rename) using `pathlib.Path`.

## Optional Streamlit MVC (`src/app/`)

| Layer | Path | Responsibility |
| :--- | :--- | :--- |
| Pages (controllers) | `src/app/pages/`, `src/app/00_Startpage.py` | Thin entrypoints; wire logic → views; no calculation logic |
| Logic (model) | `src/app/logic/` | Pure-Python fetching/caching/processing; returns DataFrames or plain data; no `st.*` calls |
| Views | `src/app/views/` | Pure UI rendering; never reads files directly |

Simple feature → one file per layer (`logic/foo.py` + `views/foo.py`); complex feature →
a subdirectory package with `__init__.py` (e.g., `logic/stock_detail/`).

**Escape hatch:** very simple pages can skip the MVC split entirely and be implemented in
a single file (e.g., directly in the page script) — use MVC only when a page needs it.
