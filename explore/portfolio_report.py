"""Build the focused portfolio strategy report from reproducible TOML configuration."""

import argparse
import sys
from pathlib import Path

from loguru import logger

from src.portfolio.report import (
    DEFAULT_PORTFOLIO_CONFIG,
    build_report_data,
    load_report_config,
    write_html_report,
)
from src.simulation.market import DEFAULT_MACRO_CONFIG

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "data" / "portfolio_report.html"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_PORTFOLIO_CONFIG)
    parser.add_argument("--market-config", type=Path, default=DEFAULT_MACRO_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main(argv: list[str] | None = None) -> int:
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    args = build_parser().parse_args(argv)
    config = load_report_config(args.config)
    data = build_report_data(config, market_config_path=args.market_config)
    write_html_report(data, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
