"""Model selection and availability page."""

from __future__ import annotations

import streamlit as st

from config.settings import get_settings
from src.ai.ollama_client import OllamaClient
from src.utils.exceptions import LocalAssistError

settings = get_settings()
client = OllamaClient(settings)

st.title("🧠 Model Selection")
st.caption("Choose which local Ollama model to use. Benchmarking always runs models sequentially (never all at once).")

server_ok = client.is_server_running()
if not server_ok:
    st.error(
        f"Ollama is not reachable at {settings.ollama_base_url}. Start Ollama and refresh."
    )
    st.stop()

try:
    installed = client.list_models()
except LocalAssistError as exc:
    st.error(str(exc))
    st.stop()

st.subheader("Configured benchmark models")
st.write(
    "These are the three models the project benchmarks. They are configured in `.env` / `config/settings.py` "
    "and must not be silently substituted."
)

for name in settings.benchmark_models:
    available = name in installed
    col1, col2 = st.columns([3, 1])
    with col1:
        if available:
            st.success(f"{name} — installed")
        else:
            st.error(f"{name} — MISSING")
    with col2:
        if not available:
            st.code(f"ollama pull {name}")

st.divider()
st.subheader("Select active model for chat")
available_configured = [m for m in settings.benchmark_models if m in installed]
options = available_configured or settings.benchmark_models
current = st.session_state.get("selected_model", options[0])
if current not in options:
    current = options[0]

selected = st.selectbox("Active model", options=options, index=options.index(current))
st.session_state["selected_model"] = selected
st.info(f"Active model: **{selected}**. The AI Chat page will use this model.")

if available_configured:
    st.subheader("Quick local generation test")
    st.write("Runs a tiny prompt on the selected model to confirm it responds. The model is unloaded after the test.")
    if st.button("Run quick test", type="primary"):
        prompt = "Reply with a short JSON object: {\"status\":\"ok\",\"model\":\"<name>\"}. Return JSON only."
        try:
            with st.spinner(f"Testing {selected}..."):
                result = client.generate(model=selected, prompt=prompt, num_predict=60, keep_alive=0)
            st.success("Model responded.")
            st.code((result.get("response") or "").strip()[:1000])
            st.json({
                "wall_time_seconds": round(result.get("_wall_time_seconds", 0.0), 3),
                "tokens_per_second": round(result.get("_tokens_per_second", 0.0), 3),
                "eval_count": result.get("eval_count"),
            })
        except LocalAssistError as exc:
            st.error(str(exc))
        finally:
            # Best-effort unload to respect sequential/low-memory rule.
            client.unload_model(selected)

st.divider()
st.subheader("All installed Ollama models")
st.code("\n".join(installed) if installed else "(none)")
