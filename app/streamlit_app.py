"""Streamlit entry point:  uv run streamlit run app/streamlit_app.py"""

import logging
import sys
from pathlib import Path

# isort: off
import interview_simulator  # noqa: F401  - must come first: clears antivirus-injected SSLKEYLOGFILE on Windows
import streamlit as st
# isort: on

sys.path.insert(0, str(Path(__file__).parent))  # make ui_common importable from views

st.set_page_config(page_title="Interview by Rohan", page_icon="🎙️", layout="wide")
logging.basicConfig(level=logging.WARNING)

pages = st.navigation([
    st.Page("views/interview.py", title="Interview", icon="🎙️", default=True),
    st.Page("views/history.py", title="History", icon="📈"),
])
pages.run()
