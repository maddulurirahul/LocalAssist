"""Tests for transparent quality scoring."""

from __future__ import annotations

from src.benchmark.dataset import BenchmarkQuestion
from src.benchmark.scoring import score_answer


def make_question() -> BenchmarkQuestion:
    return BenchmarkQuestion(
        id="Q1",
        category="factual",
        question="What is the capital of France?",
        reference_answer="The capital of France is Paris.",
        evaluation_criteria="Must name Paris.",
        reference_keywords=["paris"],
    )


def test_exact_keyword_answer_high_score() -> None:
    result = score_answer(make_question(), "The capital of France is Paris.")
    assert result.correctness >= 4
    assert result.overall > 3.0


def test_wrong_answer_low_score() -> None:
    result = score_answer(make_question(), "I do not know.")
    assert result.correctness == 0
    assert result.overall < 2.0


def test_empty_answer_zero() -> None:
    result = score_answer(make_question(), "   ")
    assert result.correctness == 0
    assert result.relevance == 0
    assert result.completeness == 0
    assert result.overall == 0.0
