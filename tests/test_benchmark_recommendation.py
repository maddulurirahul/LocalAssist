"""Tests for transparent recommendation."""

from __future__ import annotations

from src.benchmark.recommendation import recommend_models


def base_summaries() -> list[dict]:
    return [
        {
            "model_name": "fast",
            "question_count": 40,
            "avg_quality_overall": 3.0,
            "avg_tokens_per_second": 50.0,
            "peak_process_rss_mb": 800.0,
            "validation_success_rate_percent": 100.0,
            "avg_response_time_seconds": 1.0,
        },
        {
            "model_name": "good",
            "question_count": 40,
            "avg_quality_overall": 4.5,
            "avg_tokens_per_second": 25.0,
            "peak_process_rss_mb": 1000.0,
            "validation_success_rate_percent": 95.0,
            "avg_response_time_seconds": 2.0,
        },
    ]


def test_recommendation_ranks_both() -> None:
    rec = recommend_models(base_summaries())
    assert rec["status"] == "ok"
    assert len(rec["ranking"]) == 2
    assert rec["recommended_model"] is not None
    assert rec["ranking"][0]["overall_score"] >= rec["ranking"][1]["overall_score"]


def test_recommendation_custom_weights_change_outcome() -> None:
    summaries = base_summaries()
    quality_heavy = recommend_models(summaries, weight_quality=1.0, weight_speed=0.0, weight_memory=0.0, weight_reliability=0.0)
    speed_heavy = recommend_models(summaries, weight_quality=0.0, weight_speed=1.0, weight_memory=0.0, weight_reliability=0.0)
    assert quality_heavy["recommended_model"] == "good"
    assert speed_heavy["recommended_model"] == "fast"


def test_no_winner_with_empty_data() -> None:
    rec = recommend_models([])
    assert rec["status"] == "incomplete"
    assert rec["recommended_model"] is None


def test_incomplete_when_no_questions() -> None:
    summaries = base_summaries()
    summaries[0]["question_count"] = 0
    rec = recommend_models(summaries)
    assert rec["status"] == "incomplete"
    assert rec["recommended_model"] is None
