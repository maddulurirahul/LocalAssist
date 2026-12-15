"""Tests for Pydantic schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.ai.schemas import BenchmarkRecord, ModelAnswer, ValidationStatus


def test_model_answer_valid() -> None:
    answer = ModelAnswer(
        answer="42",
        summary="The answer is 42.",
        confidence=0.9,
        reasoning_summary="Based on the provided context.",
    )
    assert answer.confidence == 0.9


def test_model_answer_rejects_bad_confidence() -> None:
    with pytest.raises(ValidationError):
        ModelAnswer(answer="x", summary="s", confidence=1.5, reasoning_summary="r")


def test_model_answer_rejects_empty() -> None:
    with pytest.raises(ValidationError):
        ModelAnswer(answer="  ", summary="s", confidence=0.5, reasoning_summary="r")


def test_benchmark_record_defaults() -> None:
    rec = BenchmarkRecord(question_id="q1", model_name="llama3.2:1b")
    assert rec.validation_status == ValidationStatus.VALID
    assert rec.retry_count == 0
    assert rec.processing_time == 0.0
