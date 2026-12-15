"""Transparent answer-quality scoring for benchmark results.

Scoring is rubric-based and deterministic (no LLM judge). It uses the
reference answer and reference keywords as a transparent heuristic.
Scores are intended to be human-reviewable; the UI exposes per-question
answers and reference answers so a reviewer can override/inspect.

Rubric (0-5 per dimension):
- Correctness: does the answer contain the key facts/expected result?
- Relevance: does the answer address the asked question (not off-topic)?
- Completeness: does it cover the main points from the reference/criteria?

The automatic score is a documented heuristic, not ground truth.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from src.benchmark.dataset import BenchmarkQuestion


_WORD_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)?", re.IGNORECASE)


@dataclass(slots=True)
class ScoreResult:
    """Quality score for one answer."""

    correctness: int
    relevance: int
    completeness: int
    overall: float
    method: str = "auto_heuristic_v1"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "correctness": self.correctness,
            "relevance": self.relevance,
            "completeness": self.completeness,
            "overall": self.overall,
            "method": self.method,
            "notes": self.notes,
        }


def score_answer(question: BenchmarkQuestion, answer: str) -> ScoreResult:
    """Score an answer against the reference using a transparent heuristic."""
    if not answer or not answer.strip():
        return ScoreResult(0, 0, 0, 0.0, notes="Empty answer.")

    ans = answer.strip().lower()
    ref = question.reference_answer.lower()
    qtext = question.question.lower()

    # Keyword coverage (primary signal).
    keywords = [k.lower() for k in question.reference_keywords]
    if keywords:
        hits = sum(1 for k in keywords if k in ans)
        coverage = hits / len(keywords)
    else:
        # Fallback: overlap with reference tokens.
        coverage = _token_overlap(ref, ans)

    correctness = _scale_0_5(coverage)

    # Relevance: question-token overlap + keyword presence.
    q_overlap = _token_overlap(qtext, ans)
    # Penalize very short or generic answers.
    relevance_raw = 0.6 * coverage + 0.4 * q_overlap
    if len(ans.split()) < 3:
        relevance_raw *= 0.4
    relevance = _scale_0_5(relevance_raw)

    # Completeness: blend keyword coverage and reference token overlap.
    ref_overlap = _token_overlap(ref, ans)
    completeness_raw = 0.7 * coverage + 0.3 * ref_overlap
    # Small bonus/guard for reasonably sized answers.
    word_count = len(ans.split())
    if word_count < 5:
        completeness_raw *= 0.7
    completeness = _scale_0_5(completeness_raw)

    overall = round((correctness + relevance + completeness) / 3, 2)
    notes = (
        f"keyword_coverage={coverage:.2f}; question_overlap={q_overlap:.2f}; "
        f"reference_overlap={ref_overlap:.2f}; words={word_count}"
    )
    return ScoreResult(
        correctness=correctness,
        relevance=relevance,
        completeness=completeness,
        overall=overall,
        notes=notes,
    )


def _token_overlap(reference: str, answer: str) -> float:
    """Simple token overlap ratio (recall-oriented)."""
    ref_tokens = {t for t in _WORD_RE.findall(reference.lower()) if len(t) > 2}
    ans_tokens = {t for t in _WORD_RE.findall(answer.lower()) if len(t) > 2}
    if not ref_tokens:
        return 0.0
    return len(ref_tokens & ans_tokens) / len(ref_tokens)


def _scale_0_5(value: float) -> int:
    """Map a 0..1 value to an integer 0..5 rubric score."""
    v = max(0.0, min(1.0, value))
    # Thresholds chosen to be conservative for small-model outputs.
    if v >= 0.95:
        return 5
    if v >= 0.75:
        return 4
    if v >= 0.55:
        return 3
    if v >= 0.35:
        return 2
    if v >= 0.15:
        return 1
    return 0
