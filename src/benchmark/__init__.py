"""Benchmarking engine package for LocalAssist (Phase 2).

Modules:
- dataset: load and validate the fixed question set
- runner: sequential 3-model benchmark execution with real metrics
- scoring: transparent reference-based quality scoring
- storage: unique run folders plus JSON/CSV exports
- recommendation: transparent weighted model ranking
- report: UI helpers for saved runs
"""

from src.benchmark.recommendation import recommend_models
from src.benchmark.runner import BenchmarkRunner

__all__ = ["BenchmarkRunner", "recommend_models"]
