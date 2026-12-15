r"""Run a LocalAssist benchmark from the command line.

Example:
    .\.venv\Scripts\python.exe scripts\run_benchmark.py --warmup-runs 0 --measured-runs 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Make project root importable when running this script directly.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import get_settings
from src.benchmark.runner import BenchmarkRunner
from src.utils.logging_config import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local multi-model benchmark.")
    parser.add_argument("--models", help="Comma-separated model names (default: configured models).")
    parser.add_argument("--dataset", help="Path to dataset JSON (default: configured dataset).")
    parser.add_argument("--warmup-runs", type=int, default=None, help="Warm-up runs per model.")
    parser.add_argument("--measured-runs", type=int, default=None, help="Measured full dataset passes per model.")
    parser.add_argument("--max-retries", type=int, default=None, help="Max structured-output retries.")
    parser.add_argument("--cooldown", type=float, default=None, help="Seconds to rest between models.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_file)

    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None

    def progress(event: dict[str, Any]) -> None:
        kind = event.get("event")
        if kind == "model_start":
            print(f"\n[{event.get('model_index')}/{event.get('model_count')}] Starting {event.get('model')}")
        elif kind == "question_end":
            print(
                f"  {event.get('question_id')}: {event.get('status')} "
                f"({event.get('processing_time')}s)"
            )
        elif kind == "model_end":
            print(f"Finished {event.get('model')}")
            summary = event.get("summary") or {}
            print(
                "  "
                + ", ".join(
                    [
                        f"valid={summary.get('validation_success_rate_percent')}%",
                        f"avg={summary.get('avg_response_time_seconds')}s",
                        f"tok/s={summary.get('avg_tokens_per_second')}",
                        f"peakRSS={summary.get('peak_process_rss_mb')}MB",
                        f"quality={summary.get('avg_quality_overall')}/5",
                    ]
                )
            )

    runner = BenchmarkRunner(settings)
    result = runner.run(
        model_names=models,
        dataset_path=Path(args.dataset) if args.dataset else None,
        warmup_runs=args.warmup_runs,
        measured_runs=args.measured_runs,
        max_retries=args.max_retries,
        cooldown_seconds=args.cooldown,
        progress_callback=progress,
    )
    print("\nBenchmark complete.")
    print(f"Run ID: {result['run_id']}")
    print(f"Results: {result['run_dir']}")
    print("Files: summary.json, records.json, records.csv, model_summaries.json, model_summaries.csv")


if __name__ == "__main__":
    main()
