"""Benchmark dataset loading and validation.

The dataset is a JSON file with a fixed set of questions. All models must be
evaluated against the same questions and prompt structure.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.utils.exceptions import BenchmarkError


REQUIRED_CATEGORIES = {
    "factual",
    "conceptual",
    "reasoning",
    "summarization",
    "explanation",
    "extraction",
}


@dataclass(slots=True)
class BenchmarkQuestion:
    """A single benchmark question with reference answer and scoring hints."""

    id: str
    category: str
    question: str
    reference_answer: str
    evaluation_criteria: str
    reference_keywords: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BenchmarkQuestion":
        """Create and validate a question from a raw dict."""
        required = ["id", "category", "question", "reference_answer", "evaluation_criteria"]
        missing = [k for k in required if not str(data.get(k, "")).strip()]
        if missing:
            raise BenchmarkError(f"Question is missing required fields: {missing}. Data: {data!r}")
        keywords = data.get("reference_keywords", [])
        if keywords is None:
            keywords = []
        if not isinstance(keywords, list):
            raise BenchmarkError(f"reference_keywords must be a list for question {data.get('id')!r}.")
        return cls(
            id=str(data["id"]).strip(),
            category=str(data["category"]).strip().lower(),
            question=str(data["question"]).strip(),
            reference_answer=str(data["reference_answer"]).strip(),
            evaluation_criteria=str(data["evaluation_criteria"]).strip(),
            reference_keywords=[str(k).strip().lower() for k in keywords if str(k).strip()],
        )


def load_dataset(path: str | Path, *, require_categories: bool = True) -> list[BenchmarkQuestion]:
    """Load and validate the benchmark dataset JSON file."""
    path = Path(path)
    if not path.exists():
        raise BenchmarkError(f"Benchmark dataset not found: {path}")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BenchmarkError(f"Benchmark dataset is not valid JSON: {exc}") from exc

    if isinstance(raw, dict):
        questions_raw = raw.get("questions")
        if not isinstance(questions_raw, list):
            raise BenchmarkError("Dataset JSON must contain a 'questions' list.")
    elif isinstance(raw, list):
        questions_raw = raw
    else:
        raise BenchmarkError("Dataset JSON must be an object with 'questions' or a list.")

    if not questions_raw:
        raise BenchmarkError("Benchmark dataset contains no questions.")

    questions = [BenchmarkQuestion.from_dict(item) for item in questions_raw]
    validate_dataset(questions, require_categories=require_categories)
    return questions


def validate_dataset(
    questions: list[BenchmarkQuestion], *, require_categories: bool = True
) -> None:
    """Validate dataset completeness and uniqueness."""
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        duplicates = sorted({qid for qid in ids if ids.count(qid) > 1})
        raise BenchmarkError(f"Duplicate question IDs found: {duplicates}")

    categories = {q.category for q in questions}
    missing_categories = REQUIRED_CATEGORIES - categories
    if require_categories and missing_categories:
        raise BenchmarkError(
            f"Dataset missing required categories: {sorted(missing_categories)}. "
            f"Present: {sorted(categories)}"
        )

    for q in questions:
        if not q.reference_keywords:
            # Not fatal, but warn-worthy; we keep it strict enough to be useful.
            # Allow empty keywords only if criteria exists (criteria does).
            pass


def dataset_summary(questions: list[BenchmarkQuestion]) -> dict[str, Any]:
    """Return a small summary for logs/UI."""
    by_cat: dict[str, int] = {}
    for q in questions:
        by_cat[q.category] = by_cat.get(q.category, 0) + 1
    return {
        "total_questions": len(questions),
        "categories": by_cat,
        "question_ids": [q.id for q in questions],
    }
