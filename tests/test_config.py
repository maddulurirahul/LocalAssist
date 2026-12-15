"""Tests for configuration loading."""

from __future__ import annotations

import os

from config.settings import Settings


def test_default_models_present() -> None:
    settings = Settings()
    assert "llama3.2:1b" in settings.benchmark_models
    assert "gemma3:1b" in settings.benchmark_models
    assert "qwen2.5:1.5b" in settings.benchmark_models


def test_env_model_override(monkeypatch) -> None:
    monkeypatch.setenv("BENCHMARK_MODELS", "a:1b,b:2b")
    settings = Settings()
    assert settings.benchmark_models == ["a:1b", "b:2b"]


def test_ensure_directories(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("USER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LOG_FILE", str(tmp_path / "data/logs/app.log"))
    monkeypatch.setenv("BENCHMARK_RESULTS_DIR", str(tmp_path / "data/benchmark_results"))
    settings = Settings()
    settings.ensure_directories()
    assert (tmp_path / "data").exists()
    assert (tmp_path / "data/logs").exists()
    assert (tmp_path / "data/benchmark_results").exists()
