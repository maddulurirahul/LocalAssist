"""Metric helpers for benchmark runs."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import psutil


@dataclass(slots=True)
class MemorySnapshot:
    """Memory snapshot in megabytes.

    process_rss_mb: RAM used by the current Python process (includes loaded libs/app state).
    system_used_mb: total system RAM used (all processes). Useful for context but not
    model-specific.
    system_available_mb: available system RAM.
    """

    process_rss_mb: float
    system_used_mb: float
    system_available_mb: float
    system_percent: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def take_memory_snapshot() -> MemorySnapshot:
    """Capture current process and system memory usage."""
    process = psutil.Process()
    rss_mb = process.memory_info().rss / (1024 * 1024)
    vm = psutil.virtual_memory()
    return MemorySnapshot(
        process_rss_mb=round(rss_mb, 2),
        system_used_mb=round(vm.used / (1024 * 1024), 2),
        system_available_mb=round(vm.available / (1024 * 1024), 2),
        system_percent=round(vm.percent, 2),
    )


def compute_memory_delta_mb(before: MemorySnapshot, peak: MemorySnapshot) -> dict[str, float]:
    """Compute memory increase from baseline to peak."""
    return {
        "process_rss_delta_mb": round(peak.process_rss_mb - before.process_rss_mb, 2),
        "system_used_delta_mb": round(peak.system_used_mb - before.system_used_mb, 2),
    }


def safe_mean(values: list[float]) -> float:
    """Return mean or 0.0 for empty lists."""
    if not values:
        return 0.0
    return sum(values) / len(values)
