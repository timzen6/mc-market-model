"""Start page of the Streamlit app.

MVC entrypoint: the numbered page script is kept thin - it calls the logic
layer for data and hands it to the view layer for rendering.
"""

import streamlit as st

from src.app.logic.startpage import get_startpage_content
from src.app.views.startpage import render_startpage
from src.settings import APP_NAME

st.set_page_config(page_title=APP_NAME, layout="centered")
render_startpage(get_startpage_content())
