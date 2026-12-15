"""AI chat page — basic local Q&A with optional document context."""

from __future__ import annotations

import streamlit as st

from config.settings import get_settings
from src.ai.ollama_client import OllamaClient
from src.utils.exceptions import LocalAssistError
from src.utils.logging_config import get_logger
from src.utils.text import truncate_text

logger = get_logger("ui.chat")
settings = get_settings()
client = OllamaClient(settings)

st.title("💬 AI Chat")
st.caption("Ask questions locally. If documents are loaded, their content is used as context (Phase 1 basic mode).")

# Sidebar controls
with st.sidebar:
    st.subheader("Chat settings")
    model = st.selectbox(
        "Model",
        options=settings.benchmark_models,
        index=settings.benchmark_models.index(st.session_state.get("selected_model", settings.benchmark_models[0]))
        if st.session_state.get("selected_model") in settings.benchmark_models
        else 0,
    )
    st.session_state["selected_model"] = model
    use_docs = st.checkbox("Use uploaded documents as context", value=True)
    max_context_chars = st.slider("Max context characters", min_value=1000, max_value=20000, value=8000, step=500)
    if st.button("Clear chat history"):
        st.session_state["chat_messages"] = []
        st.rerun()

    st.markdown("---")
    st.write("**Ollama:**", "Online" if client.is_server_running() else "Offline")
    st.write("**Documents loaded:**", len(st.session_state.get("documents", [])))

# Render history
for msg in st.session_state.get("chat_messages", []):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        meta = msg.get("meta")
        if meta:
            with st.expander("Response details", expanded=False):
                st.json(meta)

def build_context() -> tuple[str, list[dict]]:
    """Build a simple context string from loaded documents (Phase 1)."""
    docs = st.session_state.get("documents", [])
    if not docs or not use_docs:
        return "", []
    parts = []
    sources = []
    total = 0
    for doc in docs:
        remaining = max_context_chars - total
        if remaining <= 0:
            break
        snippet = doc["text"][:remaining]
        parts.append(f"### Source: {doc['name']}\n{snippet}")
        sources.append({"name": doc["name"], "chars_used": len(snippet)})
        total += len(snippet)
    return "\n\n".join(parts), sources


question = st.chat_input("Ask a question about your documents or a general study question...")
if question:
    st.session_state["chat_messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner(f"Generating answer with {model} (local)..."):
            context, sources = build_context()
            try:
                result = client.generate_structured_answer(
                    model=model,
                    question=question,
                    context=context,
                    max_retries=settings.benchmark_max_retries,
                    keep_alive=settings.ollama_keep_alive,
                )
                parsed = result["parsed"]
                answer_text = parsed.get("answer", "").strip() or "(No answer returned.)"
                summary = parsed.get("summary", "")
                confidence = parsed.get("confidence", 0.0)
                reasoning = parsed.get("reasoning_summary", "")

                # Display answer
                st.markdown(answer_text)
                if summary:
                    st.caption(f"**Summary:** {summary}")

                meta = {
                    "model": model,
                    "confidence": confidence,
                    "reasoning_summary": reasoning,
                    "processing_time_seconds": round(result.get("processing_time", 0.0), 3),
                    "tokens_per_second": round(result.get("tokens_per_second", 0.0), 3),
                    "validation_status": result.get("validation_status"),
                    "retry_count": result.get("retry_count", 0),
                    "sources_used": sources,
                    "context_chars": len(context),
                }
                if result.get("error"):
                    meta["error"] = result["error"]
                    st.warning(f"Structured output issue: {result['error']}")

                with st.expander("Response details", expanded=False):
                    st.json(meta)

                # Store in history
                st.session_state["chat_messages"].append(
                    {"role": "assistant", "content": answer_text, "meta": meta}
                )
                logger.info("Chat answer generated model=%s valid=%s", model, result.get("validation_status"))

            except LocalAssistError as exc:
                err_msg = f"Error: {exc}"
                st.error(err_msg)
                st.session_state["chat_messages"].append({"role": "assistant", "content": err_msg, "meta": {"error": str(exc)}})
                logger.exception("Chat generation failed")
            except Exception as exc:
                err_msg = f"Unexpected error: {exc}"
                st.error(err_msg)
                st.session_state["chat_messages"].append({"role": "assistant", "content": err_msg, "meta": {"error": str(exc)}})
                logger.exception("Unexpected chat error")
