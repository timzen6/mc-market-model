"""Validate the stage-1 macro scenario (configs/macro_baseline.toml) end to end.

Generates the [scenarios, quarters, assets] log-return tensor together with the
regime histories, attaches simple returns and cumulative value paths in Polars, and
reports sanity stats: terminal total returns, per-quarter simple returns, cumulative
paths for selected scenarios, and market-phase (regime) statistics.

Outputs (all under data/, which is gitignored):
- data/explore_report.html : self-contained HTML report (tables + figures + config JSON)
- data/config.json         : the whole scenario config as JSON

Educational exploration only - simulated paths are a statistical stress test,
not a forecast.
"""

import json
import tomllib
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import polars as pl

from src.simulation.export import macro_to_polars
from src.simulation.market import DEFAULT_MACRO_CONFIG, MarketPhase, generate_market_tensor

SEED = 42
NUM_SCENARIOS = 10_000  # validation habit: ~10,000 traces
NUM_QUARTERS = 120  # 30 years
YEARS = NUM_QUARTERS // 4
ASSETS = ["stocks", "bonds", "cash"]
QUANTILES = [0.10, 0.25, 0.75, 0.90]
# Fixed color maps so every plot uses the same color per asset / market phase.
ASSET_COLORS = {"stocks": "#636EFA", "bonds": "#EF553B", "cash": "#00CC96"}
PHASE_COLORS = {"NORMAL": "#00CC96", "DEFLATION": "#EF553B", "RATE_HIKE": "#FFA15A"}
PHASE_NAMES = {phase.value: phase.name for phase in MarketPhase}
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
REPORT_HTML = DATA_DIR / "explore_report.html"
CONFIG_JSON = DATA_DIR / "config.json"

TABLE_CSS = """
table { border-collapse: collapse; margin: 1em 0; font-family: sans-serif; font-size: 13px; }
th, td { border: 1px solid #ccc; padding: 4px 10px; text-align: right; }
th { background: #eef2f5; }
tr:nth-child(even) { background: #f7f9fa; }
td:first-child, th:first-child { text-align: left; }
pre { background: #f6f8fa; padding: 1em; overflow-x: auto; font-size: 12px; }
"""


def write_config_json(out_path: Path, config_path: Path = DEFAULT_MACRO_CONFIG) -> str:
    """Dump the scenario config (TOML) as JSON, written atomically (tmp + rename)."""
    with config_path.open("rb") as fh:
        data = tomllib.load(fh)
    json_text = json.dumps(data, indent=2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / (out_path.name + ".tmp")
    tmp_path.write_text(json_text)
    tmp_path.rename(out_path)
    return json_text


def summary_stats(frame: pl.DataFrame, value_col: str) -> pl.DataFrame:
    """Mean, median and quantiles of ``value_col`` per asset class."""
    return (
        frame.group_by("asset")
        .agg(
            pl.col(value_col).mean().alias("mean"),
            pl.col(value_col).median().alias("median"),
            *[pl.col(value_col).quantile(q).alias(f"q{int(q * 100):02d}") for q in QUANTILES],
        )
        .sort("asset")
    )


def round_for_display(frame: pl.DataFrame, ndigits: int = 4) -> pl.DataFrame:
    """Round float columns (via Float64, so float32 artifacts don't leak into the report)."""
    return frame.with_columns(pl.col(pl.Float32, pl.Float64).cast(pl.Float64).round(ndigits))


def as_percent(col: pl.Expr, ndigits: int = 2) -> pl.Expr:
    return (col * 100).round(ndigits).cast(pl.String) + " %"


def zoom_range(frame: pl.DataFrame, col: str, lo: float, hi: float) -> list[float]:
    """x-range covering the bulk of ``col`` so plots stay zoomed in despite fat tails."""
    q = frame.select(pl.col(col).quantile(lo).alias("lo"), pl.col(col).quantile(hi).alias("hi"))
    return [float(q["lo"][0]), float(q["hi"][0])]


def write_html_report(
    tables: list[tuple[str, pl.DataFrame]],
    figures: list[tuple[str, go.Figure]],
    path: Path,
    config_json_text: str,
) -> None:
    """Write one self-contained HTML report (atomic: write .tmp, then rename)."""
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        f"<style>{TABLE_CSS}</style>",
        "<title>mc-market-model explore report</title></head><body>",
        "<h1>Stage-1 macro scenario validation</h1>",
        f"<p>{NUM_SCENARIOS} scenarios x {NUM_QUARTERS} quarters, seed {SEED}, "
        "config: configs/macro_baseline.toml. Educational stress test, not a forecast.</p>",
    ]
    for title, table in tables:
        parts.append(f"<h2>{title}</h2>")
        parts.append(round_for_display(table).to_pandas().to_html(index=False, classes="stats"))
    for idx, (title, fig) in enumerate(figures):
        parts.append(f"<h2>{title}</h2>")
        # plotly.js is loaded from CDN once, in the first figure only.
        parts.append(fig.to_html(full_html=False, include_plotlyjs="cdn" if idx == 0 else False))
    run_and_config = {
        "run": {"seed": SEED, "num_scenarios": NUM_SCENARIOS, "num_quarters": NUM_QUARTERS},
        "config": json.loads(config_json_text),
    }
    parts.append("<h2>Run &amp; config (JSON)</h2>")
    parts.append(f"<pre>{json.dumps(run_and_config, indent=2)}</pre>")
    parts.append("</body></html>")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / (path.name + ".tmp")
    tmp_path.write_text("\n".join(parts))
    tmp_path.rename(path)
    print(f"HTML report written to {path}")


def main() -> None:
    tables: list[tuple[str, pl.DataFrame]] = []
    figures: list[tuple[str, go.Figure]] = []

    def add_table(title: str, frame: pl.DataFrame) -> None:
        tables.append((title, frame))
        print(f"=== {title} ===")
        print(frame)

    def add_fig(title: str, fig: go.Figure) -> None:
        figures.append((title, fig))

    # --- generate the macro simulation: histories and returns from one call ---
    result = generate_market_tensor(
        num_scenarios=NUM_SCENARIOS, num_quarters=NUM_QUARTERS, seed=SEED
    )
    df = macro_to_polars(result.histories, result.returns)

    # Long format + derived columns: simple return and cumulative value of 1 unit.
    long = (
        df.unpivot(
            ASSETS,
            index=["scenario", "step", "year", "quarter", "phase"],
            variable_name="asset",
            value_name="log_return",
        )
        .with_columns(
            (pl.col("log_return").exp() - 1.0).alias("simple_return"),
            pl.col("log_return").cum_sum().over(["scenario", "asset"]).alias("cum_log"),
        )
        .with_columns(pl.col("cum_log").exp().alias("cum_value"))
        .with_columns(
            # Drawdown below the running peak, as a positive magnitude in [0, 1].
            (
                1.0
                - pl.col("cum_value") / pl.col("cum_value").cum_max().over(["scenario", "asset"])
            ).alias("drawdown")
        )
        .with_columns(
            pl.col("phase").replace_strict(PHASE_NAMES, return_dtype=pl.String).alias("phase_name")
        )
    )

    # --- terminal total returns, CAGR, and max drawdown (stage-1 sanity metrics) ---
    terminal = long.filter(pl.col("step") == NUM_QUARTERS - 1).with_columns(
        (pl.col("cum_value") - 1.0).alias("total_return"),
        (pl.col("cum_value").pow(1.0 / YEARS) - 1.0).alias("cagr"),
    )
    add_table(
        "Terminal total return over 30 years (per asset, across scenarios)",
        summary_stats(terminal, "total_return"),
    )
    add_table(
        "Annualized CAGR over 30 years (per asset, across scenarios)",
        summary_stats(terminal, "cagr"),
    )
    max_drawdowns = long.group_by(["scenario", "asset"]).agg(
        pl.col("drawdown").max().alias("max_drawdown")
    )
    add_table(
        "Max drawdown per scenario over 30 years (per asset, across scenarios)",
        summary_stats(max_drawdowns, "max_drawdown"),
    )

    # --- per-quarter simple (non-log) returns ---
    simple_stats = summary_stats(long, "simple_return").with_columns(
        (pl.col("mean") * 4).alias("mean_annualized")
    )
    add_table(
        "Quarterly simple returns (per asset, across all scenario-quarters)",
        simple_stats,
    )

    # --- histograms, density normalized to 1, zoomed to the bulk of the distribution ---
    add_fig(
        "Terminal total return over 30y (density normalized to 1)",
        px.histogram(
            terminal,
            x="total_return",
            color="asset",
            color_discrete_map=ASSET_COLORS,
            histnorm="probability density",
            barmode="overlay",
            opacity=0.6,
            range_x=zoom_range(terminal, "total_return", lo=0.01, hi=0.99),
        ),
    )
    # 10% sample keeps the 3.6M-row histogram fast and the report small; density is unchanged.
    simple_sample = long.sample(fraction=0.1, seed=SEED)
    add_fig(
        "Quarterly simple returns (density normalized to 1)",
        px.histogram(
            simple_sample,
            x="simple_return",
            color="asset",
            color_discrete_map=ASSET_COLORS,
            histnorm="probability density",
            barmode="overlay",
            opacity=0.6,
            range_x=zoom_range(simple_sample, "simple_return", lo=0.005, hi=0.995),
        ),
    )

    # --- cumulative value paths for selected scenarios (worst/median/best stocks) ---
    stock_terminal = terminal.filter(pl.col("asset") == "stocks").sort("cum_value")
    selected = [
        stock_terminal["scenario"][0],
        stock_terminal["scenario"][NUM_SCENARIOS // 2],
        stock_terminal["scenario"][-1],
    ]
    paths = long.filter(pl.col("scenario").is_in(selected)).with_columns(
        pl.col("scenario").cast(pl.String)
    )
    fig_paths = px.line(
        paths,
        x="step",
        y="cum_value",
        color="asset",
        color_discrete_map=ASSET_COLORS,
        facet_col="scenario",
        facet_col_wrap=3,
    )
    # Log scale: relative moves stay readable across asset classes with very different levels.
    fig_paths.update_yaxes(type="log")
    add_fig(
        "Cumulative value of 1 unit over time (worst / median / best stock scenario)",
        fig_paths,
    )

    # --- market phase (regime) statistics ---
    quarters = long.unique(["scenario", "step", "phase_name"])
    phase_share = (
        quarters.group_by("phase_name")
        .agg(pl.len().alias("quarters"))
        .with_columns(as_percent(pl.col("quarters") / pl.col("quarters").sum()).alias("share"))
        .sort("phase_name")
    )
    add_table("Market phase shares (fraction of all scenario-quarters)", phase_share)

    # Zero-fill (scenario, phase) combinations that never occur: per-phase means and
    # histograms must be over ALL scenarios, not only those that saw the phase >= 1 time.
    phase_counts = (
        quarters.select("scenario")
        .unique()
        .join(quarters.select("phase_name").unique(), how="cross")
        .join(
            quarters.group_by(["scenario", "phase_name"]).agg(pl.len().alias("count")),
            on=["scenario", "phase_name"],
            how="left",
        )
        .with_columns(pl.col("count").fill_null(0))
    )
    mean_counts = (
        phase_counts.group_by("phase_name")
        .agg(pl.col("count").mean().alias("mean_count"))
        .with_columns(as_percent(pl.col("mean_count") / NUM_QUARTERS).alias("share_of_quarters"))
        .sort("phase_name")
    )
    add_table("Mean per-scenario phase counts (share of the 120 quarters)", mean_counts)

    add_fig(
        "Per-scenario market-phase counts (density normalized to 1)",
        px.histogram(
            phase_counts,
            x="count",
            color="phase_name",
            color_discrete_map=PHASE_COLORS,
            facet_col="phase_name",
            facet_col_wrap=3,
            histnorm="probability density",
        ),
    )

    # --- write all outputs ---
    config_json_text = write_config_json(CONFIG_JSON)
    print(f"Config JSON written to {CONFIG_JSON}")
    write_html_report(tables, figures, REPORT_HTML, config_json_text)


if __name__ == "__main__":
    main()
