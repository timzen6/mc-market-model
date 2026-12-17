"""Logic for the start page: prepares the data that the view renders."""

from src.settings import APP_NAME, load_settings


def get_startpage_content() -> dict[str, str]:
    """Build the content shown on the start page."""
    settings = load_settings()
    return {
        "title": APP_NAME,
        "status": f"Status: template skeleton is up and running (APP_ENV={settings.app_env}).",
    }
