"""LocalAssist - Offline AI Assistant & Multi-Model Benchmarking System.

Streamlit entry point. Run with:
    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is importable when Streamlit runs this file.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from config.settings import get_settings
from src.utils.logging_config import setup_logging


settings = get_settings()
setup_logging(settings.log_level, settings.log_file)

st.set_page_config(
    page_title="LocalAssist",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Shared session state defaults.
st.session_state.setdefault("selected_model", settings.benchmark_models[0] if settings.benchmark_models else "")
st.session_state.setdefault("chat_messages", [])
st.session_state.setdefault("documents", [])  # list of {name, text, chars, uploaded_at}
st.session_state.setdefault("last_benchmark_run", None)

home_page = st.Page("pages/1_Home.py", title="Home Dashboard", icon=":material/home:", default=True)
upload_page = st.Page("pages/2_Upload_Documents.py", title="Document Upload", icon=":material/upload_file:")
chat_page = st.Page("pages/3_AI_Chat.py", title="AI Chat", icon=":material/chat:")
models_page = st.Page("pages/4_Model_Selection.py", title="Model Selection", icon=":material/model_training:")
benchmark_page = st.Page("pages/5_Benchmarking.py", title="Model Benchmarking", icon=":material/assessment:")
comparison_page = st.Page("pages/6_Comparison_Dashboard.py", title="Comparison Dashboard", icon=":material/bar_chart:")
settings_page = st.Page("pages/7_Settings.py", title="Settings", icon=":material/settings:")

nav = st.navigation(
    [home_page, upload_page, chat_page, models_page, benchmark_page, comparison_page, settings_page]
)
nav.run()
