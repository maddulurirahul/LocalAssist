"""Home dashboard page."""

from __future__ import annotations

import streamlit as st

from config.settings import get_settings
from src.ai.ollama_client import OllamaClient


settings = get_settings()
client = OllamaClient(settings)

st.title("🏠 LocalAssist")
st.caption("Offline AI Assistant & Multi-Model Benchmarking System — fully local, no external AI APIs.")

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Configured benchmark models", len(settings.benchmark_models))
with col2:
    st.metric("Loaded documents", len(st.session_state.get("documents", [])))
with col3:
    st.metric("Chat messages", len(st.session_state.get("chat_messages", [])))

st.divider()
st.subheader("Local Ollama status")

server_ok = client.is_server_running()
if server_ok:
    st.success(f"Ollama is running at {settings.ollama_base_url}")
    try:
        installed = client.list_models()
    except Exception as exc:
        installed = []
        st.error(f"Could not list models: {exc}")

    st.write("**Installed models:**")
    if installed:
        st.code("\n".join(installed))
    else:
        st.warning("No models installed yet.")

    st.write("**Configured benchmark models (must be available before benchmarking):**")
    for model in settings.benchmark_models:
        available = model in installed
        label = f"{model} — {'available' if available else 'MISSING (run: ollama pull ' + model + ')'}"
        if available:
            st.success(label)
        else:
            st.error(label)
else:
    st.error(
        f"Ollama is not reachable at {settings.ollama_base_url}. "
        "Start Ollama (open the Ollama app or run `ollama serve`) then refresh this page."
    )

st.divider()
st.subheader("How to use LocalAssist (Phase 1)")
st.markdown(
    """
1. **Model Selection** — confirm the three benchmark models are installed.
2. **Document Upload** — upload PDF, TXT, or DOCX study materials.
3. **AI Chat** — ask questions; answers can use uploaded document context.
4. **Benchmarking / Comparison** — available in Phase 2 (placeholder pages for now).

All processing stays on your machine. No OpenAI/Gemini/Anthropic/cloud AI APIs are used.
"""
)

st.info(
    "Phase 1 status: foundation, Ollama integration, document extraction, structured output validation, "
    "and a basic local Q&A chat are implemented. Multi-model benchmarking is implemented (Phase 2)."
)
