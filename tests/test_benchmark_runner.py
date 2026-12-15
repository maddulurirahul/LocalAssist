"""Unit/integration tests for the benchmark runner using mocked Ollama responses."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from config.settings import Settings
from src.benchmark.runner import BenchmarkRunner


class FakeOllamaClient:
    """Minimal fake OllamaClient that returns deterministic structured answers."""

    def __init__(self, *, fail_first: bool = False) -> None:
        self.calls: list[str] = []
        self.fail_first = fail_first
        self.models_loaded: list[str] = []
        self.unloaded: list[str] = []

    def is_server_running(self) -> bool:
        return True

    def list_models(self) -> list[str]:
        return ["llama3.2:1b", "gemma3:1b", "qwen2.5:1.5b"]

    def verify_models_available(self, model_names: list[str]) -> dict[str, bool]:
        available = set(self.list_models())
        return {m: m in available for m in model_names}

    def unload_model(self, model_name: str) -> None:
        self.unloaded.append(model_name)

    def generate_structured_answer(self, *, model: str, question: str, context: str = "", max_retries: int = 2, keep_alive=None) -> dict:
        self.calls.append(model)
        if self.fail_first and len(self.calls) == 1:
            return {
                "parsed": {"answer": "", "summary": "", "confidence": 0.0, "reasoning_summary": ""},
                "raw_response": "not json",
                "validation_status": "invalid_json",
                "retry_count": max_retries,
                "processing_time": 0.01,
                "tokens_per_second": 0.0,
                "error": "invalid json",
            }
        return {
            "parsed": {
                "answer": "Paris",
                "summary": "The answer is Paris.",
                "confidence": 0.9,
                "reasoning_summary": "Based on the reference facts.",
            },
            "raw_response": '{"answer":"Paris","summary":"The answer is Paris.","confidence":0.9,"reasoning_summary":"Based on the reference facts."}',
            "validation_status": "valid",
            "retry_count": 0,
            "processing_time": 0.02,
            "tokens_per_second": 30.0,
            "error": None,
        }


def make_settings(tmp_path: Path) -> Settings:
    dataset = tmp_path / "dataset.json"
    questions = []
    for i in range(3):
        questions.append({
            "id": f"Q{i+1}",
            "category": ["factual", "reasoning", "extraction"][i],
            "question": f"Question {i+1}?",
            "reference_answer": "Paris is the capital of France.",
            "evaluation_criteria": "Must mention Paris.",
            "reference_keywords": ["paris"],
        })
    dataset.write_text(json.dumps({"questions": questions}), encoding="utf-8")

    # Use separate env so Settings picks temp paths.
    import os
    os.environ["BENCHMARK_DATASET"] = str(dataset)
    os.environ["BENCHMARK_RESULTS_DIR"] = str(tmp_path / "results")

    settings = Settings()
    return settings


def test_runner_runs_models_sequentially(tmp_path, monkeypatch) -> None:
    settings = make_settings(tmp_path)
    fake = FakeOllamaClient()
    runner = BenchmarkRunner(settings, fake)  # type: ignore[arg-type]

    result = runner.run(
        model_names=["llama3.2:1b", "gemma3:1b"],
        warmup_runs=0,
        measured_runs=1,
        max_retries=2,
        cooldown_seconds=0.0,
    )

    assert result["summary"]["status"] == "completed"
    assert len(result["records"]) == 6  # 3 questions x 2 models
    # Sequential: all first-model calls before second-model calls.
    assert fake.calls[:3] == ["llama3.2:1b"] * 3
    assert fake.calls[3:] == ["gemma3:1b"] * 3
    # Preflight unload clears stale models; then each model is unloaded after its block.
    assert fake.unloaded == ["llama3.2:1b", "gemma3:1b", "llama3.2:1b", "gemma3:1b"]

    run_dir = Path(result["run_dir"])
    assert (run_dir / "summary.json").exists()
    assert (run_dir / "records.json").exists()
    assert (run_dir / "records.csv").exists()
    assert (run_dir / "model_summaries.json").exists()
    data = json.loads((run_dir / "records.json").read_text(encoding="utf-8"))
    assert len(data) == 6


def test_runner_warmup_and_repeat(tmp_path, monkeypatch) -> None:
    settings = make_settings(tmp_path)
    fake = FakeOllamaClient()
    runner = BenchmarkRunner(settings, fake)  # type: ignore[arg-type]

    result = runner.run(
        model_names=["llama3.2:1b"],
        warmup_runs=1,
        measured_runs=2,
        max_retries=1,
        cooldown_seconds=0.0,
    )
    # 1 warmup + 3*2 measured = 7 total generation calls.
    assert len(fake.calls) == 7
    assert len(result["records"]) == 6
    assert result["summary"]["status"] == "completed"


def test_runner_records_retry_failure(tmp_path, monkeypatch) -> None:
    settings = make_settings(tmp_path)
    fake = FakeOllamaClient(fail_first=True)
    runner = BenchmarkRunner(settings, fake)  # type: ignore[arg-type]

    result = runner.run(
        model_names=["llama3.2:1b"],
        warmup_runs=0,
        measured_runs=1,
        max_retries=0,
        cooldown_seconds=0.0,
    )
    records = result["records"]
    assert records[0]["validation_status"] == "invalid_json"
    assert records[0]["is_valid_json_schema"] is False
    assert result["model_summaries"][0]["failed_responses"] >= 1


def test_progress_callback_receives_events(tmp_path, monkeypatch) -> None:
    settings = make_settings(tmp_path)
    fake = FakeOllamaClient()
    runner = BenchmarkRunner(settings, fake)  # type: ignore[arg-type]
    events = []

    def cb(event: dict) -> None:
        events.append(event["event"])

    runner.run(
        model_names=["llama3.2:1b"],
        warmup_runs=0,
        measured_runs=1,
        max_retries=0,
        cooldown_seconds=0.0,
        progress_callback=cb,
    )
    assert "model_start" in events
    assert "question_start" in events
    assert "question_end" in events
    assert "model_end" in events
