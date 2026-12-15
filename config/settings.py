"""Application configuration loaded from environment variables.

All settings have safe defaults so the app can run locally without a .env file.
Model names and paths remain configurable to satisfy the project requirements.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the project root when present; missing file is fine.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def _resolve_project_path(value: str | Path, project_root: Path) -> Path:
    """Resolve a configured path relative to the project root when needed."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path


def _split_csv(value: str) -> list[str]:
    """Split a comma-separated string into a clean list."""
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(slots=True)
class Settings:
    """Central runtime configuration for LocalAssist."""

    # App
    app_name: str = field(default_factory=lambda: os.getenv("APP_NAME", "LocalAssist"))
    project_root: Path = PROJECT_ROOT
    user_data_dir: Path = field(
        default_factory=lambda: _resolve_project_path(os.getenv("USER_DATA_DIR", "data"), PROJECT_ROOT)
    )
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    log_file: Path = field(
        default_factory=lambda: _resolve_project_path(
            os.getenv("LOG_FILE", "data/logs/localassist.log"), PROJECT_ROOT
        )
    )

    # Ollama
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    )
    ollama_generate_timeout: int = field(
        default_factory=lambda: int(os.getenv("OLLAMA_GENERATE_TIMEOUT", "300"))
    )
    ollama_keep_alive: str = field(default_factory=lambda: os.getenv("OLLAMA_KEEP_ALIVE", "0"))
    ollama_num_predict: int = field(default_factory=lambda: int(os.getenv("OLLAMA_NUM_PREDICT", "512")))
    ollama_temperature: float = field(default_factory=lambda: float(os.getenv("OLLAMA_TEMPERATURE", "0.2")))

    # Models (configurable; never loaded all at once during benchmarking)
    benchmark_models: list[str] = field(
        default_factory=lambda: _split_csv(
            os.getenv("BENCHMARK_MODELS", "llama3.2:1b,gemma3:1b,qwen2.5:1.5b")
        )
    )

    # D:-friendly local cache/temp locations (important when C: is low on space).
    # These are configurable and only applied to process env when unset.
    temp_dir: Path = field(
        default_factory=lambda: _resolve_project_path(os.getenv("LOCALASSIST_TMP_DIR", ".cache/tmp"), PROJECT_ROOT)
    )
    pip_cache_dir: Path = field(
        default_factory=lambda: _resolve_project_path(os.getenv("PIP_CACHE_DIR", ".cache/pip"), PROJECT_ROOT)
    )
    hf_home: Path = field(
        default_factory=lambda: _resolve_project_path(os.getenv("HF_HOME", ".cache/huggingface"), PROJECT_ROOT)
    )
    huggingface_hub_cache: Path = field(
        default_factory=lambda: _resolve_project_path(
            os.getenv("HUGGINGFACE_HUB_CACHE", ".cache/huggingface/hub"), PROJECT_ROOT
        )
    )
    transformers_cache: Path = field(
        default_factory=lambda: _resolve_project_path(
            os.getenv("TRANSFORMERS_CACHE", ".cache/huggingface/transformers"), PROJECT_ROOT
        )
    )

    # Benchmarking
    benchmark_max_retries: int = field(default_factory=lambda: int(os.getenv("BENCHMARK_MAX_RETRIES", "2")))
    benchmark_warmup_runs: int = field(default_factory=lambda: int(os.getenv("BENCHMARK_WARMUP_RUNS", "1")))
    benchmark_measured_runs: int = field(default_factory=lambda: int(os.getenv("BENCHMARK_MEASURED_RUNS", "1")))
    benchmark_cooldown_seconds: float = field(
        default_factory=lambda: float(os.getenv("BENCHMARK_COOLDOWN_SECONDS", "3"))
    )
    benchmark_dataset: Path = field(
        default_factory=lambda: PROJECT_ROOT / os.getenv("BENCHMARK_DATASET", "data/benchmark/questions.json")
    )
    benchmark_results_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / os.getenv("BENCHMARK_RESULTS_DIR", "data/benchmark_results")
    )

    # Recommendation weights (must sum to 1.0 for intuitive interpretation)
    benchmark_weight_quality: float = field(
        default_factory=lambda: float(os.getenv("BENCHMARK_WEIGHT_QUALITY", "0.40"))
    )
    benchmark_weight_speed: float = field(
        default_factory=lambda: float(os.getenv("BENCHMARK_WEIGHT_SPEED", "0.20"))
    )
    benchmark_weight_memory: float = field(
        default_factory=lambda: float(os.getenv("BENCHMARK_WEIGHT_MEMORY", "0.15"))
    )
    benchmark_weight_reliability: float = field(
        default_factory=lambda: float(os.getenv("BENCHMARK_WEIGHT_RELIABILITY", "0.25"))
    )

    def ensure_directories(self) -> None:
        """Create runtime directories that the app expects to exist."""
        for path in (
            self.user_data_dir,
            self.user_data_dir / "uploads",
            self.user_data_dir / "logs",
            self.user_data_dir / "benchmark_results",
            self.benchmark_results_dir,
            self.log_file.parent,
            self.temp_dir,
            self.pip_cache_dir,
            self.hf_home,
            self.huggingface_hub_cache,
            self.transformers_cache,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def configure_local_cache_env(self) -> dict[str, str]:
        """Apply D:-friendly cache/temp paths to process env when not already set.

        Existing user/system environment variables are preserved.
        Returns the variables that were actually set by this call.
        """
        desired = {
            "TEMP": str(self.temp_dir),
            "TMP": str(self.temp_dir),
            "PIP_CACHE_DIR": str(self.pip_cache_dir),
            "HF_HOME": str(self.hf_home),
            "HUGGINGFACE_HUB_CACHE": str(self.huggingface_hub_cache),
            "TRANSFORMERS_CACHE": str(self.transformers_cache),
        }
        applied: dict[str, str] = {}
        for key, value in desired.items():
            if not os.environ.get(key):
                os.environ[key] = value
                applied[key] = value
        return applied


def get_settings() -> Settings:
    """Return a settings object with directories ensured."""
    settings = Settings()
    settings.configure_local_cache_env()
    settings.ensure_directories()
    return settings
