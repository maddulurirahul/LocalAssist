"""Comparison dashboard - charts and ranking from real benchmark results."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from config.settings import get_settings
from src.benchmark.recommendation import recommend_models
from src.benchmark.report import get_available_runs, load_run_data, records_to_dataframe, summaries_to_dataframe

settings = get_settings()

st.title("📈 Benchmark Comparison Dashboard")
st.caption("All charts/tables are generated from real saved benchmark runs. No fabricated values.")

runs = get_available_runs(settings.benchmark_results_dir)
if not runs:
    st.info("No benchmark runs found yet. Run a benchmark from the 'Model Benchmarking' page first.")
    st.stop()

run_ids = [r["run_id"] for r in runs]
default_run = st.session_state.get("last_benchmark_run")
index = run_ids.index(default_run) if default_run in run_ids else 0
selected_run_id = st.selectbox("Benchmark run", options=run_ids, index=index)

data = load_run_data(settings.benchmark_results_dir, selected_run_id)
summary = data.get("summary", {})
model_summaries = data.get("model_summaries", [])
records = data.get("records", [])

if not model_summaries:
    st.warning("Selected run has no model summaries. It may be incomplete.")
    st.json(summary)
    st.stop()

dfm = summaries_to_dataframe(model_summaries)
dfr = records_to_dataframe(records)

st.subheader("Run metadata")
st.json({
    "run_id": summary.get("run_id"),
    "status": summary.get("status"),
    "timestamp": summary.get("timestamp"),
    "models": summary.get("models"),
    "question_count": summary.get("question_count"),
    "settings": summary.get("settings"),
})

# Recommendation
st.subheader("Recommendation (transparent weighted scoring)")
wq = st.slider("Quality weight", 0.0, 1.0, float(settings.benchmark_weight_quality), 0.05)
ws = st.slider("Speed weight", 0.0, 1.0, float(settings.benchmark_weight_speed), 0.05)
wm = st.slider("Memory weight", 0.0, 1.0, float(settings.benchmark_weight_memory), 0.05)
wr = st.slider("Reliability weight", 0.0, 1.0, float(settings.benchmark_weight_reliability), 0.05)
rec = recommend_models(model_summaries, weight_quality=wq, weight_speed=ws, weight_memory=wm, weight_reliability=wr)

if rec.get("status") == "ok":
    st.success(f"Recommended model (based on weights): **{rec.get('recommended_model')}**")
else:
    st.warning(f"No automatic winner declared. Reason: {rec.get('reason')}")

st.write("**Ranking**")
rank_rows = []
for item in rec.get("ranking", []):
    rank_rows.append({
        "model": item["model_name"],
        "overall_score_0_100": item["overall_score"],
        "quality_score": item["component_scores"]["quality"],
        "speed_score": item["component_scores"]["speed"],
        "memory_score": item["component_scores"]["memory"],
        "reliability_score": item["component_scores"]["reliability"],
        "explanation": item["explanation"],
    })
st.dataframe(rank_rows, use_container_width=True)
with st.expander("Recommendation details / normalization"):
    st.json(rec)

st.divider()
st.subheader("Model comparison table")
st.dataframe(dfm, use_container_width=True)

# Charts
st.subheader("Charts")
c1, c2 = st.columns(2)
with c1:
    fig = px.bar(dfm, x="model_name", y="avg_response_time_seconds", title="Avg response time (seconds) - lower is better", text_auto=True)
    st.plotly_chart(fig, use_container_width=True)
with c2:
    fig = px.bar(dfm, x="model_name", y="avg_tokens_per_second", title="Avg tokens/second - higher is better", text_auto=True)
    st.plotly_chart(fig, use_container_width=True)

c3, c4 = st.columns(2)
with c3:
    fig = px.bar(dfm, x="model_name", y="peak_process_rss_mb", title="Peak process RSS (MB) - lower is better", text_auto=True)
    st.plotly_chart(fig, use_container_width=True)
with c4:
    fig = px.bar(dfm, x="model_name", y="avg_quality_overall", title="Avg quality overall (0-5) - higher is better", text_auto=True)
    st.plotly_chart(fig, use_container_width=True)

c5, c6 = st.columns(2)
with c5:
    fig = px.bar(dfm, x="model_name", y="validation_success_rate_percent", title="Structured output validation success (%)", text_auto=True)
    st.plotly_chart(fig, use_container_width=True)
with c6:
    # Show success vs failures
    fail_df = dfm.melt(id_vars=["model_name"], value_vars=["successful_responses", "failed_responses"], var_name="result", value_name="count")
    fig = px.bar(fail_df, x="model_name", y="count", color="result", barmode="group", title="Successful vs failed responses", text_auto=True)
    st.plotly_chart(fig, use_container_width=True)

# Quality breakdown
st.subheader("Quality breakdown")
qdf = dfm.melt(id_vars=["model_name"], value_vars=["avg_correctness", "avg_relevance", "avg_completeness"], var_name="dimension", value_name="score")
fig = px.bar(qdf, x="model_name", y="score", color="dimension", barmode="group", title="Quality dimensions (0-5)", text_auto=True)
st.plotly_chart(fig, use_container_width=True)

# Per-question details
if not dfr.empty:
    st.subheader("Per-question results")
    with st.expander("Show per-question table"):
        st.dataframe(dfr, use_container_width=True)
    st.caption("Quality scores are automatic heuristics (reference-keyword/overlap). Use the Benchmarking page to inspect answers for human review.")
else:
    st.info("No per-question records found for this run.")

st.divider()
st.subheader("Measurement notes")
st.markdown(
    """
- **Response time:** wall-clock time around the Ollama generation call (includes model work and local HTTP overhead).
- **Model load time:** first generation time for a model in the run (cold load + generation) when no warm-up was used; if warm-up is used, load time is captured during warm-up.
- **Tokens/sec:** `eval_count / eval_duration` from Ollama when available, otherwise `eval_count / wall_time`.
- **RAM:** process RSS (Python process) is reported as the model-specific proxy in this harness; system RAM is also recorded for context. Both are real measured values, not estimates.
- **Quality:** automatic heuristic (0-5) using reference keywords/token overlap. Human review is recommended for final judgement.
"""
)
