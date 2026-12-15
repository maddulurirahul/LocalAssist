"""Helpers for loading and presenting benchmark results in the UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.benchmark.recommendation import recommend_models
from src.benchmark.storage import list_runs, load_run


def get_available_runs(results_dir: str | Path) -> list[dict[str, Any]]:
    """Return available benchmark runs."""
    return list_runs(results_dir)


def load_run_data(results_dir: str | Path, run_id: str) -> dict[str, Any]:
    """Load a single run by id from the results directory."""
    run_dir = Path(results_dir) / run_id
    data = load_run(run_dir)
    # Attach recommendation computed from measured summaries.
    summaries = data.get("model_summaries", []) or []
    if summaries:
        data["recommendation"] = recommend_models(summaries)
    else:
        data["recommendation"] = None
    return data


def records_to_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert stored JSON records to a flat DataFrame for display/charts."""
    if not records:
        return pd.DataFrame()
    rows = []
    for r in records:
        score = r.get("quality_score") or {}
        mem_peak = r.get("memory_peak_mb") or {}
        mem_delta = r.get("memory_delta_mb") or {}
        rows.append({
            "model_name": r.get("model_name"),
            "question_id": r.get("question_id"),
            "category": r.get("category"),
            "is_valid": r.get("is_valid_json_schema"),
            "validation_status": r.get("validation_status"),
            "retry_count": r.get("retry_count"),
            "processing_time_seconds": r.get("processing_time_seconds"),
            "tokens_per_second": r.get("tokens_per_second"),
            "peak_process_rss_mb": mem_peak.get("process_rss_mb"),
            "process_rss_delta_mb": mem_delta.get("process_rss_delta_mb"),
            "correctness": score.get("correctness"),
            "relevance": score.get("relevance"),
            "completeness": score.get("completeness"),
            "quality_overall": score.get("overall"),
            "answer": r.get("answer"),
            "reference_answer": r.get("reference_answer"),
            "error": r.get("error"),
        })
    return pd.DataFrame(rows)


def summaries_to_dataframe(model_summaries: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert model summaries to a DataFrame."""
    if not model_summaries:
        return pd.DataFrame()
    rows = []
    for m in model_summaries:
        rows.append({
            "model_name": m.get("model_name"),
            "avg_response_time_seconds": m.get("avg_response_time_seconds"),
            "avg_tokens_per_second": m.get("avg_tokens_per_second"),
            "peak_process_rss_mb": m.get("peak_process_rss_mb"),
            "avg_process_rss_delta_mb": m.get("avg_process_rss_delta_mb"),
            "avg_quality_overall": m.get("avg_quality_overall"),
            "avg_correctness": m.get("avg_correctness"),
            "avg_relevance": m.get("avg_relevance"),
            "avg_completeness": m.get("avg_completeness"),
            "validation_success_rate_percent": m.get("validation_success_rate_percent"),
            "successful_responses": m.get("successful_responses"),
            "failed_responses": m.get("failed_responses"),
            "total_retries": m.get("total_retries"),
            "model_load_time_seconds": m.get("model_load_time_seconds"),
        })
    return pd.DataFrame(rows)
