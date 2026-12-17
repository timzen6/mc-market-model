"""Streamlit app package (MVC skeleton).

Layout:
- Numbered page scripts (e.g. ``00_Startpage.py``) are thin entrypoints that
  wire logic to views.
- ``logic/`` holds the business logic: pure Python, no Streamlit UI calls.
- ``views/`` holds the rendering: pure ``st.*`` calls, no calculations.
- ``pages/`` is reserved for additional Streamlit pages.
"""
