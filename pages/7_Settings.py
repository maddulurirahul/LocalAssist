"""Settings / diagnostics page."""

from __future__ import annotations

import platform
import sys

import psutil
import streamlit as st

from config.settings import get_settings
from src.ai.ollama_client import OllamaClient

settings = get_settings()
client = OllamaClient(settings)

st.title("⚙️ Settings & Diagnostics")
st.caption("Local configuration and environment diagnostics. No external AI APIs are used.")

st.subheader("Runtime configuration")
st.json(
    {
        "app_name": settings.app_name,
        "ollama_base_url": settings.ollama_base_url,
        "ollama_generate_timeout_seconds": settings.ollama_generate_timeout,
        "ollama_keep_alive": settings.ollama_keep_alive,
        "ollama_num_predict": settings.ollama_num_predict,
        "ollama_temperature": settings.ollama_temperature,
        "benchmark_models": settings.benchmark_models,
        "benchmark_max_retries": settings.benchmark_max_retries,
        "log_file": str(settings.log_file),
        "data_dir": str(settings.user_data_dir),
        "temp_dir": str(settings.temp_dir),
    }
)

st.subheader("Environment")
mem = psutil.virtual_memory()
st.json(
    {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(mem.total / (1024**3), 2),
        "ram_available_gb": round(mem.available / (1024**3), 2),
        "ram_used_percent": mem.percent,
    }
)

st.subheader("Ollama connectivity")
if client.is_server_running():
    st.success(f"Connected to Ollama at {settings.ollama_base_url}")
    try:
        st.write("Installed models:")
        st.code("\n".join(client.list_models()) or "(none)")
    except Exception as exc:
        st.error(str(exc))
else:
    st.error(f"Cannot reach Ollama at {settings.ollama_base_url}")

st.subheader("Safety / constraints")
st.markdown(
    """
- **Local-only inference:** Ollama is used for LLM calls; no OpenAI/Gemini/Anthropic APIs.
- **Sequential benchmarking:** models are run one at a time; models are unloaded between runs when appropriate.
- **No silent substitution:** if a configured model is missing, the app reports an error.
- **Structured output:** responses are validated with Pydantic; invalid outputs are retried with limits.
"""
)
