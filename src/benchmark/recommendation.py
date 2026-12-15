"""Transparent model recommendation based on measured benchmark results.

The recommendation uses configurable weights and only real measured metrics.
It does not declare a winner when data is incomplete.
"""

from __future__ import annotations

from typing import Any


def recommend_models(
    model_summaries: list[dict[str, Any]],
    *,
    weight_quality: float = 0.40,
    weight_speed: float = 0.20,
    weight_memory: float = 0.15,
    weight_reliability: float = 0.25,
) -> dict[str, Any]:
    """Rank models using a transparent weighted score.

    Normalization (higher is better for all normalized components):
    - quality: avg_quality_overall / 5
    - speed: avg_tokens_per_second / max(avg_tokens_per_second across models)
    - memory: min(peak_process_rss_mb) / peak_process_rss_mb (lower peak is better)
    - reliability: validation_success_rate_percent / 100

    If required metrics are missing/zero in a way that prevents fair ranking,
    recommendation is marked incomplete.
    """
    if not model_summaries:
        return {
            "status": "incomplete",
            "reason": "No model summaries available.",
            "weights": _weights_dict(weight_quality, weight_speed, weight_memory, weight_reliability),
            "ranking": [],
            "recommended_model": None,
        }

    weights = _normalize_weights(weight_quality, weight_speed, weight_memory, weight_reliability)
    max_tps = max((float(m.get("avg_tokens_per_second", 0.0) or 0.0) for m in model_summaries), default=0.0)
    min_peak = min((float(m.get("peak_process_rss_mb", 0.0) or 0.0) for m in model_summaries if float(m.get("peak_process_rss_mb", 0.0) or 0.0) > 0), default=0.0)

    # Completeness checks.
    incomplete_reasons: list[str] = []
    for m in model_summaries:
        if int(m.get("question_count", 0) or 0) <= 0:
            incomplete_reasons.append(f"{m.get('model_name', '?')}: no measured questions")
        if m.get("avg_response_time_seconds") is None:
            incomplete_reasons.append(f"{m.get('model_name', '?')}: missing response time")
    if max_tps <= 0:
        incomplete_reasons.append("tokens_per_second unavailable for all models; speed score uses 0")
    if min_peak <= 0:
        incomplete_reasons.append("peak process memory unavailable for all models; memory score uses 0")

    ranking: list[dict[str, Any]] = []
    for m in model_summaries:
        quality = max(0.0, min(1.0, float(m.get("avg_quality_overall", 0.0) or 0.0) / 5.0))
        tps = float(m.get("avg_tokens_per_second", 0.0) or 0.0)
        speed = (tps / max_tps) if max_tps > 0 else 0.0
        peak = float(m.get("peak_process_rss_mb", 0.0) or 0.0)
        memory = (min_peak / peak) if (min_peak > 0 and peak > 0) else 0.0
        reliability = max(0.0, min(1.0, float(m.get("validation_success_rate_percent", 0.0) or 0.0) / 100.0))

        overall = (
            weights["quality"] * quality
            + weights["speed"] * speed
            + weights["memory"] * memory
            + weights["reliability"] * reliability
        )
        ranking.append({
            "model_name": m.get("model_name"),
            "overall_score": round(overall * 100, 2),  # 0-100 for display
            "component_scores": {
                "quality": round(quality * 100, 2),
                "speed": round(speed * 100, 2),
                "memory": round(memory * 100, 2),
                "reliability": round(reliability * 100, 2),
            },
            "raw_metrics": {
                "avg_quality_overall": m.get("avg_quality_overall"),
                "avg_response_time_seconds": m.get("avg_response_time_seconds"),
                "avg_tokens_per_second": m.get("avg_tokens_per_second"),
                "peak_process_rss_mb": m.get("peak_process_rss_mb"),
                "validation_success_rate_percent": m.get("validation_success_rate_percent"),
                "failed_responses": m.get("failed_responses"),
            },
            "explanation": _explain(m),
        })

    ranking.sort(key=lambda x: x["overall_score"], reverse=True)
    status = "ok" if not incomplete_reasons else "incomplete"
    recommended = ranking[0]["model_name"] if ranking and status == "ok" else None
    return {
        "status": status,
        "reason": "; ".join(incomplete_reasons) if incomplete_reasons else "Recommendation based on measured benchmark metrics.",
        "weights": weights,
        "ranking": ranking,
        "recommended_model": recommended,
    }


def _weights_dict(quality: float, speed: float, memory: float, reliability: float) -> dict[str, float]:
    return {"quality": quality, "speed": speed, "memory": memory, "reliability": reliability}


def _normalize_weights(quality: float, speed: float, memory: float, reliability: float) -> dict[str, float]:
    total = quality + speed + memory + reliability
    if total <= 0:
        return {"quality": 0.4, "speed": 0.2, "memory": 0.15, "reliability": 0.25}
    return {
        "quality": quality / total,
        "speed": speed / total,
        "memory": memory / total,
        "reliability": reliability / total,
    }


def _explain(m: dict[str, Any]) -> str:
    return (
        f"Quality {m.get('avg_quality_overall', 0)}/5, "
        f"avg {m.get('avg_response_time_seconds', 0)}s, "
        f"{m.get('avg_tokens_per_second', 0)} tok/s, "
        f"peak RSS {m.get('peak_process_rss_mb', 0)} MB, "
        f"validation {m.get('validation_success_rate_percent', 0)}%."
    )
