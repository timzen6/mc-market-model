"""Rendering for the start page.

Views only render data prepared by the logic layer - no calculations here.
"""

import streamlit as st


def render_startpage(content: dict[str, str]) -> None:
    """Render the start page from the given content mapping."""
    st.title(content["title"])
    st.write(content["status"])
