"""Tests for benchmark dataset loading and validation."""

from __future__ import annotations

import json

import pytest

from src.benchmark.dataset import load_dataset, validate_dataset
from src.utils.exceptions import BenchmarkError


def test_load_real_dataset_has_40_questions(settings=None) -> None:
    from config.settings import get_settings

    settings = get_settings()
    questions = load_dataset(settings.benchmark_dataset)
    assert len(questions) == 40
    assert len({q.id for q in questions}) == 40


def test_real_dataset_categories() -> None:
    from config.settings import get_settings

    settings = get_settings()
    questions = load_dataset(settings.benchmark_dataset)
    categories = {q.category for q in questions}
    assert categories == {
        "factual",
        "conceptual",
        "reasoning",
        "summarization",
        "explanation",
        "extraction",
    }


def test_missing_dataset_raises(tmp_path) -> None:
    with pytest.raises(BenchmarkError):
        load_dataset(tmp_path / "missing.json")


def test_duplicate_ids_raise(tmp_path) -> None:
    payload = {
        "questions": [
            {
                "id": "Q1",
                "category": "factual",
                "question": "q",
                "reference_answer": "a",
                "evaluation_criteria": "c",
            },
            {
                "id": "Q1",
                "category": "conceptual",
                "question": "q2",
                "reference_answer": "a2",
                "evaluation_criteria": "c2",
            },
        ]
    }
    p = tmp_path / "dataset.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BenchmarkError):
        load_dataset(p)


def test_missing_field_raises(tmp_path) -> None:
    payload = {"questions": [{"id": "Q1", "category": "factual", "question": "q"}]}
    p = tmp_path / "dataset.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BenchmarkError):
        load_dataset(p)
