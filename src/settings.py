"""Application settings for the template core.

Settings are loaded from the environment / ``.env`` (see ``.env.example``).
Kept outside ``src/app/`` so the core package works without the optional
Streamlit UI.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict

APP_NAME = "py-project-template"


class AppSettings(BaseSettings):
    """Application settings loaded from the environment."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "dev"
    log_level: str = "INFO"


def load_settings() -> AppSettings:
    """Load the application settings."""
    return AppSettings()
