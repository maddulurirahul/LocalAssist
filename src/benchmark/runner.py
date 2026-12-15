"""Sequential benchmark runner for LocalAssist.

Runs the same dataset against each configured model one at a time.
Collects real timing/memory/validation metrics and saves results.
No fabricated values are produced.
"""

from __future__ import annotations

import gc
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Callable, Optional

import psutil

from config.settings import Settings
from src.ai.ollama_client import OllamaClient, get_process_memory_mb
from src.ai.schemas import ValidationStatus
from src.benchmark.dataset import BenchmarkQuestion, dataset_summary, load_dataset
from src.benchmark.metrics import compute_memory_delta_mb, safe_mean, take_memory_snapshot
from src.benchmark.scoring import score_answer
from src.benchmark.storage import create_run_dir, make_run_id, save_csv, save_json
from src.utils.exceptions import BenchmarkError
from src.utils.logging_config import get_logger

logger = get_logger("benchmark.runner")

ProgressCallback = Callable[[dict[str, Any]], None]


class BenchmarkRunner:
    """Runs benchmarks sequentially across configured local models."""

    def __init__(self, settings: Settings, client: Optional[OllamaClient] = None) -> None:
        self.settings = settings
        self.client = client or OllamaClient(settings)

    def run(
        self,
        *,
        model_names: Optional[list[str]] = None,
        dataset_path: Optional[str] = None,
        max_retries: Optional[int] = None,
        warmup_runs: Optional[int] = None,
        measured_runs: Optional[int] = None,
        cooldown_seconds: Optional[float] = None,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> dict[str, Any]:
        """Execute a full benchmark run and persist results."""
        models = model_names or list(self.settings.benchmark_models)
        if not models:
            raise BenchmarkError("No benchmark models configured.")

        dataset = load_dataset(
            dataset_path or self.settings.benchmark_dataset,
            require_categories=False,  # allow a tiny dataset path for controlled tests
        )
        max_retries = self.settings.benchmark_max_retries if max_retries is None else max_retries
        warmup_runs = self.settings.benchmark_warmup_runs if warmup_runs is None else warmup_runs
        measured_runs = self.settings.benchmark_measured_runs if measured_runs is None else measured_runs
        cooldown_seconds = self.settings.benchmark_cooldown_seconds if cooldown_seconds is None else cooldown_seconds

        if warmup_runs < 0 or measured_runs < 1:
            raise BenchmarkError("warmup_runs must be >= 0 and measured_runs must be >= 1.")

        # Preflight: server + model availability. No silent substitution.
        if not self.client.is_server_running():
            raise BenchmarkError(
                f"Ollama is not reachable at {self.settings.ollama_base_url}. Start Ollama before benchmarking."
            )
        self.client.verify_models_available(models)

        # Clear any models left resident from earlier chat/test sessions.
        # This keeps the first measured model loading time meaningful and reduces
        # the chance of an out-of-memory failure on 16 GB CPU-only machines.
        for model_name in models:
            self.client.unload_model(model_name)
        time.sleep(min(2.0, max(0.0, cooldown_seconds)))

        run_id = make_run_id()
        run_dir = create_run_dir(self.settings.benchmark_results_dir, run_id)
        started_at = datetime.now().isoformat(timespec="seconds")
        logger.info("Starting benchmark run %s models=%s questions=%s", run_id, models, len(dataset))

        run_summary: dict[str, Any] = {
            "run_id": run_dir.name,
            "timestamp": started_at,
            "status": "running",
            "dataset_path": str(dataset_path or self.settings.benchmark_dataset),
            "dataset_summary": dataset_summary(dataset),
            "question_count": len(dataset),
            "models": models,
            "settings": {
                "max_retries": max_retries,
                "warmup_runs": warmup_runs,
                "measured_runs": measured_runs,
                "cooldown_seconds": cooldown_seconds,
                "num_predict": self.settings.ollama_num_predict,
                "temperature": self.settings.ollama_temperature,
                "keep_alive": self.settings.ollama_keep_alive,
                "ollama_base_url": self.settings.ollama_base_url,
            },
            "measurement_notes": {
                "process_memory_mb": "Python process RSS from psutil (includes app + model client overhead in same process).",
                "system_memory_mb": "Whole-system memory from psutil.virtual_memory(); not model-specific.",
                "model_load_time_seconds": "Wall-clock time for the first generation request to the model in this run (includes model load if cold).",
                "response_time_seconds": "Wall-clock time around Ollama generate call.",
                "tokens_per_second": "eval_count / eval_duration (ns) from Ollama when available; else eval_count / wall_time.",
                "quality_scores": "Automatic heuristic scores (0-5) based on reference keywords/overlap; human review recommended.",
            },
            "model_summaries": [],
            "records_count": 0,
        }

        all_records: list[dict[str, Any]] = []
        model_summaries: list[dict[str, Any]] = []

        try:
            for model_index, model_name in enumerate(models, start=1):
                self._emit(progress_callback, {
                    "event": "model_start",
                    "model": model_name,
                    "model_index": model_index,
                    "model_count": len(models),
                })
                model_summary, model_records = self._benchmark_model(
                    run_id=run_dir.name,
                    model_name=model_name,
                    dataset=dataset,
                    max_retries=max_retries,
                    warmup_runs=warmup_runs,
                    measured_runs=measured_runs,
                    cooldown_seconds=cooldown_seconds,
                    progress_callback=progress_callback,
                    model_index=model_index,
                    model_count=len(models),
                )
                model_summaries.append(model_summary)
                all_records.extend(model_records)

                # Persist incrementally after each model so partial runs are not lost.
                run_summary["model_summaries"] = model_summaries
                run_summary["records_count"] = len(all_records)
                save_json(run_dir / "summary.json", run_summary)
                save_json(run_dir / "records.json", all_records)
                save_json(run_dir / "model_summaries.json", model_summaries)
                save_csv(run_dir / "records.csv", _flatten_records_for_csv(all_records))
                save_csv(run_dir / "model_summaries.csv", model_summaries)

                self._emit(progress_callback, {
                    "event": "model_end",
                    "model": model_name,
                    "model_index": model_index,
                    "model_count": len(models),
                    "summary": model_summary,
                })

            run_summary["status"] = "completed"
            run_summary["completed_at"] = datetime.now().isoformat(timespec="seconds")
        except Exception as exc:
            run_summary["status"] = "failed"
            run_summary["error"] = str(exc)
            run_summary["completed_at"] = datetime.now().isoformat(timespec="seconds")
            logger.exception("Benchmark run failed: %s", exc)
            # Save what we have.
            run_summary["model_summaries"] = model_summaries
            run_summary["records_count"] = len(all_records)
            save_json(run_dir / "summary.json", run_summary)
            save_json(run_dir / "records.json", all_records)
            save_json(run_dir / "model_summaries.json", model_summaries)
            save_csv(run_dir / "records.csv", _flatten_records_for_csv(all_records))
            save_csv(run_dir / "model_summaries.csv", model_summaries)
            raise
        finally:
            run_summary["model_summaries"] = model_summaries
            run_summary["records_count"] = len(all_records)
            save_json(run_dir / "summary.json", run_summary)

        logger.info("Benchmark run %s completed. Results: %s", run_dir.name, run_dir)
        return {
            "run_id": run_dir.name,
            "run_dir": str(run_dir),
            "summary": run_summary,
            "records": all_records,
            "model_summaries": model_summaries,
        }

    def _benchmark_model(
        self,
        *,
        run_id: str,
        model_name: str,
        dataset: list[BenchmarkQuestion],
        max_retries: int,
        warmup_runs: int,
        measured_runs: int,
        cooldown_seconds: float,
        progress_callback: Optional[ProgressCallback],
        model_index: int,
        model_count: int,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Benchmark a single model sequentially and return (summary, records)."""
        # Ensure no stale model is assumed loaded; we still unload explicitly after.
        before_baseline = take_memory_snapshot()
        model_started_at = datetime.now().isoformat(timespec="seconds")
        records: list[dict[str, Any]] = []
        load_time_seconds: Optional[float] = None
        cold_start = True

        # Warmup runs (not scored as final measured answers, but recorded).
        for warmup_index in range(warmup_runs):
            q = dataset[warmup_index % len(dataset)]
            self._emit(progress_callback, {
                "event": "warmup",
                "model": model_name,
                "model_index": model_index,
                "model_count": model_count,
                "warmup_index": warmup_index + 1,
                "warmup_total": warmup_runs,
                "question_id": q.id,
            })
            warmup_result = self._run_single_generation(
                run_id=run_id,
                model_name=model_name,
                question=q,
                max_retries=max_retries,
                is_warmup=True,
                run_index=warmup_index + 1,
            )
            if load_time_seconds is None:
                # First ever request in this model session = load+generate time.
                load_time_seconds = float(warmup_result.get("processing_time", 0.0) or 0.0)
                cold_start = False
            # Do not count warmup as benchmark record.

        # Measured runs.
        for run_index in range(1, measured_runs + 1):
            for q_index, question in enumerate(dataset, start=1):
                self._emit(progress_callback, {
                    "event": "question_start",
                    "model": model_name,
                    "model_index": model_index,
                    "model_count": model_count,
                    "question_index": q_index,
                    "question_count": len(dataset),
                    "question_id": question.id,
                    "run_index": run_index,
                    "measured_runs": measured_runs,
                })
                rec = self._run_single_generation(
                    run_id=run_id,
                    model_name=model_name,
                    question=question,
                    max_retries=max_retries,
                    is_warmup=False,
                    run_index=run_index,
                )
                if load_time_seconds is None and rec.get("validation_status") != ValidationStatus.MODEL_ERROR.value:
                    load_time_seconds = float(rec.get("processing_time_seconds", 0.0) or 0.0)
                    cold_start = True
                else:
                    # load time was set by warmup or remains unknown after an error.
                    cold_start = False
                rec["model_load_time_seconds"] = load_time_seconds
                rec["cold_start"] = (q_index == 1 and run_index == 1 and warmup_runs == 0)
                records.append(rec)
                self._emit(progress_callback, {
                    "event": "question_end",
                    "model": model_name,
                    "question_id": question.id,
                    "status": rec.get("validation_status"),
                    "processing_time": rec.get("processing_time_seconds"),
                })

        # Unload and cooldown.
        unload_started = time.perf_counter()
        self.client.unload_model(model_name)
        unload_time = time.perf_counter() - unload_started
        gc.collect()
        time.sleep(max(0.0, cooldown_seconds))
        after_snapshot = take_memory_snapshot()

        summary = self._summarize_model(
            model_name=model_name,
            records=records,
            baseline=before_baseline,
            after=after_snapshot,
            load_time_seconds=load_time_seconds or 0.0,
            unload_time_seconds=unload_time,
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
            model_started_at=model_started_at,
        )
        return summary, records

    def _run_single_generation(
        self,
        *,
        run_id: str,
        model_name: str,
        question: BenchmarkQuestion,
        max_retries: int,
        is_warmup: bool,
        run_index: int,
    ) -> dict[str, Any]:
        """Run one question against one model and collect metrics."""
        baseline = take_memory_snapshot()
        peak_process_rss = baseline.process_rss_mb
        peak_system_used = baseline.system_used_mb
        peak_system_available = baseline.system_available_mb
        peak_system_percent = baseline.system_percent

        stop_event = threading.Event()

        def sample_memory() -> None:
            nonlocal peak_process_rss, peak_system_used, peak_system_available, peak_system_percent
            while not stop_event.is_set():
                snap = take_memory_snapshot()
                if snap.process_rss_mb > peak_process_rss:
                    peak_process_rss = snap.process_rss_mb
                if snap.system_used_mb > peak_system_used:
                    peak_system_used = snap.system_used_mb
                    peak_system_available = snap.system_available_mb
                    peak_system_percent = snap.system_percent
                time.sleep(0.1)

        sampler = threading.Thread(target=sample_memory, daemon=True)
        sampler.start()
        error: Optional[str] = None
        result: dict[str, Any]
        try:
            result = self.client.generate_structured_answer(
                model=model_name,
                question=question.question,
                context="",
                max_retries=max_retries,
                keep_alive=0,  # unload between runs/models is handled explicitly; keep per-call footprint low
            )
        except Exception as exc:
            error = str(exc)
            result = {
                "parsed": {"answer": "", "summary": "", "confidence": 0.0, "reasoning_summary": ""},
                "raw_response": "",
                "validation_status": ValidationStatus.MODEL_ERROR.value,
                "retry_count": 0,
                "processing_time": 0.0,
                "tokens_per_second": 0.0,
                "error": error,
            }
        finally:
            stop_event.set()
            sampler.join(timeout=2.0)

        after = take_memory_snapshot()
        # Include the final snapshot in peak calculation.
        peak_process_rss = max(peak_process_rss, after.process_rss_mb)
        peak_system_used = max(peak_system_used, after.system_used_mb)

        parsed = result.get("parsed", {}) or {}
        answer = str(parsed.get("answer", "") or "")
        score = score_answer(question, answer)
        status = str(result.get("validation_status", ValidationStatus.MODEL_ERROR.value))
        is_valid = status == ValidationStatus.VALID.value

        record: dict[str, Any] = {
            "run_record_id": str(uuid.uuid4()),
            "run_id": run_id,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "model_name": model_name,
            "question_id": question.id,
            "category": question.category,
            "question": question.question,
            "reference_answer": question.reference_answer,
            "evaluation_criteria": question.evaluation_criteria,
            "answer": answer,
            "summary": str(parsed.get("summary", "") or ""),
            "confidence": float(parsed.get("confidence", 0.0) or 0.0),
            "reasoning_summary": str(parsed.get("reasoning_summary", "") or ""),
            "processing_time_seconds": round(float(result.get("processing_time", 0.0) or 0.0), 4),
            "tokens_per_second": round(float(result.get("tokens_per_second", 0.0) or 0.0), 4),
            "validation_status": status,
            "is_valid_json_schema": is_valid,
            "retry_count": int(result.get("retry_count", 0) or 0),
            "error": result.get("error") or error,
            "raw_response": result.get("raw_response", ""),
            "is_warmup": is_warmup,
            "run_index": run_index,
            "memory_before_mb": baseline.to_dict(),
            "memory_peak_mb": {
                "process_rss_mb": round(peak_process_rss, 2),
                "system_used_mb": round(peak_system_used, 2),
                "system_available_mb": round(peak_system_available, 2),
                "system_percent": round(peak_system_percent, 2),
            },
            "memory_after_mb": after.to_dict(),
            "memory_delta_mb": {
                "process_rss_delta_mb": round(peak_process_rss - baseline.process_rss_mb, 2),
                "system_used_delta_mb": round(peak_system_used - baseline.system_used_mb, 2),
            },
            "quality_score": score.to_dict(),
            "human_review": {
                "reviewed": False,
                "reviewer": "",
                "correctness_override": None,
                "relevance_override": None,
                "completeness_override": None,
                "notes": "",
            },
        }
        return record

    def _summarize_model(
        self,
        *,
        model_name: str,
        records: list[dict[str, Any]],
        baseline: Any,
        after: Any,
        load_time_seconds: float,
        unload_time_seconds: float,
        warmup_runs: int,
        measured_runs: int,
        model_started_at: str,
    ) -> dict[str, Any]:
        """Aggregate per-question records into model-level metrics."""
        valid = [r for r in records if r.get("is_valid_json_schema")]
        invalid = [r for r in records if not r.get("is_valid_json_schema")]
        retries = [int(r.get("retry_count", 0) or 0) for r in records]
        times = [float(r.get("processing_time_seconds", 0.0) or 0.0) for r in records]
        tps = [float(r.get("tokens_per_second", 0.0) or 0.0) for r in records if float(r.get("tokens_per_second", 0.0) or 0.0) > 0]
        peak_process = [float((r.get("memory_peak_mb") or {}).get("process_rss_mb", 0.0) or 0.0) for r in records]
        delta_process = [float((r.get("memory_delta_mb") or {}).get("process_rss_delta_mb", 0.0) or 0.0) for r in records]

        correctness = [int(((r.get("quality_score") or {}).get("correctness", 0)) or 0) for r in records]
        relevance = [int(((r.get("quality_score") or {}).get("relevance", 0)) or 0) for r in records]
        completeness = [int(((r.get("quality_score") or {}).get("completeness", 0)) or 0) for r in records]
        overall = [float(((r.get("quality_score") or {}).get("overall", 0.0)) or 0.0) for r in records]

        # Category breakdown
        by_category: dict[str, dict[str, Any]] = {}
        for r in records:
            cat = str(r.get("category", "unknown"))
            by_category.setdefault(cat, {"count": 0, "avg_overall": 0.0, "valid": 0, "scores": []})
            by_category[cat]["count"] += 1
            by_category[cat]["valid"] += 1 if r.get("is_valid_json_schema") else 0
            by_category[cat]["scores"].append(float(((r.get("quality_score") or {}).get("overall", 0.0)) or 0.0))
        for cat, info in by_category.items():
            scores = info.pop("scores")
            info["avg_overall"] = round(safe_mean(scores), 3)
            info["validation_rate"] = round((info["valid"] / info["count"]) * 100, 2) if info["count"] else 0.0

        total = len(records)
        return {
            "model_name": model_name,
            "started_at": model_started_at,
            "question_count": total,
            "measured_runs": measured_runs,
            "warmup_runs": warmup_runs,
            "successful_responses": len(valid),
            "failed_responses": len(invalid),
            "validation_success_rate_percent": round((len(valid) / total) * 100, 2) if total else 0.0,
            "total_retries": sum(retries),
            "avg_retries": round(safe_mean([float(x) for x in retries]), 3),
            "avg_response_time_seconds": round(safe_mean(times), 4),
            "min_response_time_seconds": round(min(times), 4) if times else 0.0,
            "max_response_time_seconds": round(max(times), 4) if times else 0.0,
            "avg_tokens_per_second": round(safe_mean(tps), 4),
            "max_tokens_per_second": round(max(tps), 4) if tps else 0.0,
            "model_load_time_seconds": round(float(load_time_seconds), 4),
            "model_unload_time_seconds": round(float(unload_time_seconds), 4),
            "baseline_process_rss_mb": round(float(getattr(baseline, "process_rss_mb", 0.0)), 2),
            "peak_process_rss_mb": round(max(peak_process) if peak_process else 0.0, 2),
            "avg_process_rss_delta_mb": round(safe_mean(delta_process), 2),
            "max_process_rss_delta_mb": round(max(delta_process) if delta_process else 0.0, 2),
            "baseline_system_used_mb": round(float(getattr(baseline, "system_used_mb", 0.0)), 2),
            "peak_system_used_mb": round(max((float((r.get('memory_peak_mb') or {}).get('system_used_mb', 0.0)) for r in records), default=0.0), 2),
            "avg_correctness": round(safe_mean([float(x) for x in correctness]), 3),
            "avg_relevance": round(safe_mean([float(x) for x in relevance]), 3),
            "avg_completeness": round(safe_mean([float(x) for x in completeness]), 3),
            "avg_quality_overall": round(safe_mean(overall), 3),
            "category_breakdown": by_category,
            "quality_scoring_method": "auto_heuristic_v1 (reference keywords + token overlap). Human review recommended.",
        }

    def _emit(self, callback: Optional[ProgressCallback], payload: dict[str, Any]) -> None:
        if callback is None:
            return
        try:
            callback(payload)
        except Exception:
            logger.warning("Progress callback failed", exc_info=True)


def _flatten_records_for_csv(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten nested record fields for CSV export."""
    flat: list[dict[str, Any]] = []
    for r in records:
        row = dict(r)
        mem_before = row.pop("memory_before_mb", {}) or {}
        mem_peak = row.pop("memory_peak_mb", {}) or {}
        mem_after = row.pop("memory_after_mb", {}) or {}
        mem_delta = row.pop("memory_delta_mb", {}) or {}
        score = row.pop("quality_score", {}) or {}
        human = row.pop("human_review", {}) or {}
        row.update({
            "memory_before_process_rss_mb": mem_before.get("process_rss_mb"),
            "memory_before_system_used_mb": mem_before.get("system_used_mb"),
            "memory_peak_process_rss_mb": mem_peak.get("process_rss_mb"),
            "memory_peak_system_used_mb": mem_peak.get("system_used_mb"),
            "memory_after_process_rss_mb": mem_after.get("process_rss_mb"),
            "memory_after_system_used_mb": mem_after.get("system_used_mb"),
            "process_rss_delta_mb": mem_delta.get("process_rss_delta_mb"),
            "system_used_delta_mb": mem_delta.get("system_used_delta_mb"),
            "score_correctness": score.get("correctness"),
            "score_relevance": score.get("relevance"),
            "score_completeness": score.get("completeness"),
            "score_overall": score.get("overall"),
            "score_method": score.get("method"),
            "score_notes": score.get("notes"),
            "human_reviewed": human.get("reviewed"),
            "human_review_notes": human.get("notes"),
        })
        flat.append(row)
    return flat
