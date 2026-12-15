"""Benchmarking page - run the 3-model benchmark and view raw results."""

from __future__ import annotations

import streamlit as st

from config.settings import get_settings
from src.ai.ollama_client import OllamaClient
from src.benchmark.report import get_available_runs, load_run_data, summaries_to_dataframe
from src.benchmark.runner import BenchmarkRunner
from src.benchmark.storage import save_human_review
from src.utils.exceptions import LocalAssistError

settings = get_settings()
client = OllamaClient(settings)

st.title("📊 Model Benchmarking")
st.caption("Run the same 40-question dataset against each configured local model sequentially. No external AI APIs.")

# --- Preflight status ---
st.subheader("Preflight")
server_ok = client.is_server_running()
col1, col2 = st.columns(2)
with col1:
    if server_ok:
        st.success(f"Ollama reachable at {settings.ollama_base_url}")
    else:
        st.error(f"Ollama not reachable at {settings.ollama_base_url}. Start Ollama before running benchmarks.")

installed: list[str] = []
if server_ok:
    try:
        installed = client.list_models()
    except Exception as exc:
        st.error(f"Could not list models: {exc}")

with col2:
    st.write("**Configured models (sequential, never simultaneous):**")
    for m in settings.benchmark_models:
        ok = m in installed
        st.write(("✅ " if ok else "❌ ") + m + ("" if ok else "  (missing - run `ollama pull " + m + "`)"))

st.divider()

# --- Controls ---
st.subheader("Run benchmark")
st.write(
    "The benchmark uses the fixed dataset (`data/benchmark/questions.json`), identical prompt structure, "
    "Pydantic JSON validation with retries, and transparent heuristic scoring. Real measurements only."
)

with st.form("benchmark_form"):
    selected_models = st.multiselect(
        "Models to benchmark (run sequentially in this order)",
        options=settings.benchmark_models,
        default=settings.benchmark_models,
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        warmup_runs = st.number_input("Warm-up runs per model", min_value=0, max_value=3, value=int(settings.benchmark_warmup_runs))
    with c2:
        measured_runs = st.number_input("Measured runs (full dataset passes)", min_value=1, max_value=3, value=int(settings.benchmark_measured_runs))
    with c3:
        max_retries = st.number_input("Max JSON retries", min_value=0, max_value=5, value=int(settings.benchmark_max_retries))
    with c4:
        cooldown = st.number_input("Cooldown between models (s)", min_value=0.0, max_value=30.0, value=float(settings.benchmark_cooldown_seconds), step=1.0)

    confirm = st.checkbox(
        "I understand this will run local models sequentially and may take several minutes.",
        value=False,
    )
    submitted = st.form_submit_button("Run benchmark", type="primary", disabled=not server_ok)

if submitted:
    if not confirm:
        st.warning("Please confirm the checkbox before running the benchmark.")
    elif not selected_models:
        st.error("Select at least one model.")
    else:
        missing = [m for m in selected_models if m not in installed]
        if missing:
            st.error(f"Missing models: {missing}. Install them first. No substitution is performed.")
        else:
            progress = st.progress(0.0)
            status_box = st.empty()
            log_box = st.empty()
            logs: list[str] = []

            def on_progress(event: dict) -> None:
                kind = event.get("event")
                model = event.get("model", "")
                if kind == "model_start":
                    logs.append(f"Starting model {event.get('model_index')}/{event.get('model_count')}: {model}")
                elif kind == "warmup":
                    logs.append(f"[{model}] warmup {event.get('warmup_index')}/{event.get('warmup_total')} (question {event.get('question_id')})")
                elif kind == "question_start":
                    total = max(1, len(selected_models) * int(measured_runs) * 40)
                    # rough progress based on model/question
                    mi = int(event.get("model_index", 1)) - 1
                    qi = int(event.get("question_index", 1))
                    qc = int(event.get("question_count", 40))
                    frac = (mi + (qi / max(1, qc))) / max(1, len(selected_models))
                    progress.progress(min(1.0, max(0.0, frac)))
                    status_box.info(f"[{model}] question {qi}/{qc} ({event.get('question_id')}) run {event.get('run_index')}/{event.get('measured_runs')}")
                elif kind == "question_end":
                    logs.append(f"[{model}] {event.get('question_id')}: {event.get('status')} ({event.get('processing_time')}s)")
                elif kind == "model_end":
                    logs.append(f"Finished model: {model}")
                # keep log short in UI
                log_box.code("\n".join(logs[-20:]))

            runner = BenchmarkRunner(settings, client)
            try:
                with st.spinner("Benchmark running... this can take a while on CPU-only systems."):
                    result = runner.run(
                        model_names=selected_models,
                        warmup_runs=int(warmup_runs),
                        measured_runs=int(measured_runs),
                        max_retries=int(max_retries),
                        cooldown_seconds=float(cooldown),
                        progress_callback=on_progress,
                    )
                progress.progress(1.0)
                st.success(f"Benchmark completed. Run ID: {result['run_id']}")
                st.session_state["last_benchmark_run"] = result["run_id"]
                st.write(f"Results saved to: `{result['run_dir']}`")
            except LocalAssistError as exc:
                st.error(f"Benchmark failed: {exc}")
            except Exception as exc:
                st.error(f"Unexpected benchmark error: {exc}")

st.divider()

# --- Previous runs ---
st.subheader("Saved benchmark runs")
runs = get_available_runs(settings.benchmark_results_dir)
if not runs:
    st.info("No benchmark runs saved yet. Run a benchmark above to generate real results.")
else:
    run_ids = [r["run_id"] for r in runs]
    default_run = st.session_state.get("last_benchmark_run")
    index = run_ids.index(default_run) if default_run in run_ids else 0
    selected_run_id = st.selectbox("Select a run to inspect", options=run_ids, index=index)

    data = load_run_data(settings.benchmark_results_dir, selected_run_id)
    summary = data.get("summary", {})
    model_summaries = data.get("model_summaries", [])
    records = data.get("records", [])

    st.write("**Run summary**")
    st.json({
        "run_id": summary.get("run_id"),
        "status": summary.get("status"),
        "timestamp": summary.get("timestamp"),
        "models": summary.get("models"),
        "question_count": summary.get("question_count"),
        "settings": summary.get("settings"),
        "records_count": summary.get("records_count"),
    })

    if model_summaries:
        st.write("**Model summary (real measured values)**")
        st.dataframe(summaries_to_dataframe(model_summaries), use_container_width=True)

    if records:
        st.write("**Inspect per-question responses**")
        model_filter = st.selectbox("Model", options=sorted({r.get('model_name','') for r in records}))
        q_filter = st.selectbox("Question", options=[f"{r['question_id']} ({r.get('category','')})" for r in records if r.get('model_name') == model_filter])
        qid = q_filter.split()[0] if q_filter else None
        rec = next((r for r in records if r.get("model_name") == model_filter and r.get("question_id") == qid), None)
        if rec:
            st.markdown(f"**Question:** {rec.get('question')}")
            st.markdown(f"**Reference answer:** {rec.get('reference_answer')}")
            st.markdown("**Model answer:**")
            st.write(rec.get("answer") or "(empty)")
            st.json({
                "validation_status": rec.get("validation_status"),
                "retry_count": rec.get("retry_count"),
                "processing_time_seconds": rec.get("processing_time_seconds"),
                "tokens_per_second": rec.get("tokens_per_second"),
                "memory_peak_process_rss_mb": (rec.get("memory_peak_mb") or {}).get("process_rss_mb"),
                "process_rss_delta_mb": (rec.get("memory_delta_mb") or {}).get("process_rss_delta_mb"),
                "quality_score": rec.get("quality_score"),
                "human_review": rec.get("human_review"),
                "error": rec.get("error"),
            })
            with st.expander("Raw model response"):
                st.code(rec.get("raw_response") or "")

            st.markdown("**Human review (optional)**")
            st.caption(
                "Automatic scores above are heuristic. A review is stored separately and does not alter the automatic scores."
            )
            saved_reviews = data.get("human_reviews", {})
            saved_review = saved_reviews.get(rec.get("run_record_id"), {}) if isinstance(saved_reviews, dict) else {}
            with st.form(f"review_{rec.get('run_record_id')}"):
                reviewer = st.text_input("Reviewer name", value=str(saved_review.get("reviewer", "")))
                rc1, rc2, rc3 = st.columns(3)
                with rc1:
                    correctness_override = st.selectbox(
                        "Correctness (0-5)",
                        options=[None, 0, 1, 2, 3, 4, 5],
                        index=0 if saved_review.get("correctness_override") is None else int(saved_review["correctness_override"]) + 1,
                    )
                with rc2:
                    relevance_override = st.selectbox(
                        "Relevance (0-5)",
                        options=[None, 0, 1, 2, 3, 4, 5],
                        index=0 if saved_review.get("relevance_override") is None else int(saved_review["relevance_override"]) + 1,
                    )
                with rc3:
                    completeness_override = st.selectbox(
                        "Completeness (0-5)",
                        options=[None, 0, 1, 2, 3, 4, 5],
                        index=0 if saved_review.get("completeness_override") is None else int(saved_review["completeness_override"]) + 1,
                    )
                notes = st.text_area("Review notes", value=str(saved_review.get("notes", "")))
                if st.form_submit_button("Save human review"):
                    if not reviewer.strip():
                        st.warning("Enter a reviewer name before saving.")
                    else:
                        path = save_human_review(
                            data["run_dir"],
                            record_id=str(rec.get("run_record_id")),
                            reviewer=reviewer,
                            correctness=correctness_override,
                            relevance=relevance_override,
                            completeness=completeness_override,
                            notes=notes,
                        )
                        st.success(f"Saved review to {path}")
                        st.rerun()
            if saved_review:
                st.json(saved_review)
    else:
        st.info("This run has no per-question records.")
