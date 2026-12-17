"""Smoke tests for the optional Streamlit app skeleton (``src/app/``).

Kept separate from ``test_smoke.py`` so the core tests stay intact even if
the optional UI is stripped or its dependencies are not installed.
"""

from src.app.logic.startpage import get_startpage_content


def test_startpage_logic_returns_content() -> None:
    """The start page logic returns a title and a status line."""
    content = get_startpage_content()
    assert content["title"]
    assert "Status" in content["status"]
