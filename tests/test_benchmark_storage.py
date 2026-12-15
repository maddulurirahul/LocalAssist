"""Tests for benchmark result storage."""

from __future__ import annotations

import json

from src.benchmark.storage import (
    create_run_dir,
    list_runs,
    load_json,
    save_csv,
    save_human_review,
    save_json,
)


def test_create_run_dir_unique(tmp_path) -> None:
    d1 = create_run_dir(tmp_path, "run_test")
    d2 = create_run_dir(tmp_path, "run_test")
    assert d1 != d2
    assert d1.exists() and d2.exists()


def test_save_load_json(tmp_path) -> None:
    path = save_json(tmp_path / "a.json", {"x": 1})
    assert load_json(path) == {"x": 1}


def test_save_csv_flattens_nested(tmp_path) -> None:
    path = save_csv(tmp_path / "a.csv", [{"id": "q1", "nested": {"a": 1}}])
    text = path.read_text(encoding="utf-8")
    assert "id" in text
    assert 'a' in text and '1' in text


def test_save_human_review_keeps_automatic_scores(tmp_path) -> None:
    run_dir = create_run_dir(tmp_path, "run_review")
    save_json(run_dir / "records.json", [{"run_record_id": "r1", "quality_score": {"overall": 2.0}}])
    save_human_review(
        run_dir,
        record_id="r1",
        reviewer="Tester",
        correctness=5,
        relevance=None,
        completeness=4,
        notes="Reviewed manually.",
    )
    reviews = load_json(run_dir / "human_reviews.json")
    assert reviews["r1"]["reviewed"] is True
    assert reviews["r1"]["correctness_override"] == 5
    # Automatic score file is untouched.
    records = load_json(run_dir / "records.json")
    assert records[0]["quality_score"]["overall"] == 2.0


def test_list_runs_newest_first(tmp_path) -> None:
    d1 = create_run_dir(tmp_path, "run_20260101_000000")
    d2 = create_run_dir(tmp_path, "run_20260102_000000")
    save_json(d1 / "summary.json", {"timestamp": "2026-01-01T00:00:00"})
    save_json(d2 / "summary.json", {"timestamp": "2026-01-02T00:00:00"})
    runs = list_runs(tmp_path)
    assert runs[0]["run_id"] == d2.name
    assert json.loads((d1 / "summary.json").read_text(encoding="utf-8"))["timestamp"] == "2026-01-01T00:00:00"
