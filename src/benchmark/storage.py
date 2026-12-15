"""Storage helpers for benchmark results.

Results are saved per run in a unique folder under data/benchmark_results/.
No previous run is overwritten.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from src.utils.exceptions import BenchmarkError
from src.utils.logging_config import get_logger

logger = get_logger("benchmark.storage")


def make_run_id(prefix: str = "run") -> str:
    """Create a unique, sortable run id."""
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def create_run_dir(base_dir: str | Path, run_id: str) -> Path:
    """Create a unique run directory. Never overwrites an existing run."""
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    run_dir = base / run_id
    if run_dir.exists():
        # Add a suffix rather than overwriting.
        i = 2
        while True:
            candidate = base / f"{run_id}_{i}"
            if not candidate.exists():
                run_dir = candidate
                break
            i += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def save_json(path: str | Path, data: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_json(path: str | Path) -> Any:
    path = Path(path)
    if not path.exists():
        raise BenchmarkError(f"Result file not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BenchmarkError(f"Invalid JSON in {path}: {exc}") from exc


def save_csv(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    """Save rows to CSV. Fieldnames are the union of keys in stable order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path

    # Stable order: keys from first row, then any new keys.
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_cell(row.get(k)) for k in fieldnames})
    return path


def _csv_cell(value: Any) -> Any:
    """Make nested values CSV-safe."""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return value


def list_runs(base_dir: str | Path) -> list[dict[str, Any]]:
    """List saved benchmark runs (newest first)."""
    base = Path(base_dir)
    if not base.exists():
        return []
    runs: list[dict[str, Any]] = []
    for child in base.iterdir():
        if not child.is_dir():
            continue
        summary_path = child / "summary.json"
        item: dict[str, Any] = {
            "run_id": child.name,
            "path": str(child),
            "has_summary": summary_path.exists(),
        }
        if summary_path.exists():
            try:
                summary = load_json(summary_path)
                item["timestamp"] = summary.get("timestamp")
                item["models"] = summary.get("models", [])
                item["question_count"] = summary.get("question_count")
                item["status"] = summary.get("status")
            except Exception:
                item["status"] = "unreadable_summary"
        runs.append(item)
    runs.sort(key=lambda r: r.get("timestamp") or r.get("run_id") or "", reverse=True)
    return runs


def load_run(run_dir: str | Path) -> dict[str, Any]:
    """Load a run's summary, per-question records, and model summaries."""
    run_dir = Path(run_dir)
    summary = load_json(run_dir / "summary.json") if (run_dir / "summary.json").exists() else {}
    records = load_json(run_dir / "records.json") if (run_dir / "records.json").exists() else []
    model_summaries = load_json(run_dir / "model_summaries.json") if (run_dir / "model_summaries.json").exists() else []
    human_reviews = load_json(run_dir / "human_reviews.json") if (run_dir / "human_reviews.json").exists() else {}
    return {
        "run_dir": str(run_dir),
        "summary": summary,
        "records": records,
        "model_summaries": model_summaries,
        "human_reviews": human_reviews,
    }


def save_human_review(
    run_dir: str | Path,
    *,
    record_id: str,
    reviewer: str,
    correctness: int | None,
    relevance: int | None,
    completeness: int | None,
    notes: str,
) -> Path:
    """Save or update a human review for one benchmark record.

    Reviews are stored in a separate JSON file so automatic scores remain untouched.
    """
    run_dir = Path(run_dir)
    review_path = run_dir / "human_reviews.json"
    reviews = load_json(review_path) if review_path.exists() else {}
    if not isinstance(reviews, dict):
        reviews = {}
    reviews[record_id] = {
        "reviewed": True,
        "reviewer": reviewer.strip(),
        "correctness_override": correctness,
        "relevance_override": relevance,
        "completeness_override": completeness,
        "notes": notes.strip(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    return save_json(review_path, reviews)
