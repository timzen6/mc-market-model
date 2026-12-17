"""Smoke tests for the template core package (no UI dependencies)."""

from src.main import main
from src.settings import load_settings


def test_main_runs_successfully() -> None:
    """The CLI entrypoint parses empty arguments and exits with code 0."""
    assert main([]) == 0


def test_load_settings() -> None:
    """Settings load successfully and expose the documented fields."""
    settings = load_settings()
    assert isinstance(settings.app_env, str) and settings.app_env
    assert isinstance(settings.log_level, str) and settings.log_level
