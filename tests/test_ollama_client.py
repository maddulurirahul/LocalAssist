"""Tests for Ollama client logic (mocked HTTP)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from config.settings import Settings
from src.ai.ollama_client import OllamaClient, compute_tokens_per_second
from src.utils.exceptions import ModelNotFoundError, OllamaConnectionError


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text
        self.ok = 200 <= status_code < 300

    def json(self):
        return self._payload

    def raise_for_status(self):
        if not self.ok:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_compute_tokens_per_second_from_eval_metrics() -> None:
    resp = {"eval_count": 100, "eval_duration": 2_000_000_000}  # 2 seconds
    assert compute_tokens_per_second(resp, wall_time_seconds=5.0) == pytest.approx(50.0)


def test_compute_tokens_per_second_fallback_wall_time() -> None:
    resp = {"eval_count": 50}
    assert compute_tokens_per_second(resp, wall_time_seconds=10.0) == pytest.approx(5.0)


def test_verify_model_available_raises_for_missing(monkeypatch) -> None:
    settings = Settings()
    client = OllamaClient(settings)

    def fake_list_models():
        return ["llama3.2:1b"]

    monkeypatch.setattr(client, "list_models", fake_list_models)
    with pytest.raises(ModelNotFoundError):
        client.verify_model_available("gemma3:1b")


def test_verify_model_available_passes(monkeypatch) -> None:
    settings = Settings()
    client = OllamaClient(settings)
    monkeypatch.setattr(client, "list_models", lambda: ["llama3.2:1b", "gemma3:1b"])
    client.verify_model_available("gemma3:1b")  # should not raise


def test_connection_error_is_not_treated_as_schema_failure(monkeypatch) -> None:
    settings = Settings()
    client = OllamaClient(settings)

    def fake_generate(**kwargs):
        raise OllamaConnectionError("server down")

    monkeypatch.setattr(client, "generate", fake_generate)
    with pytest.raises(OllamaConnectionError):
        client.generate_structured_answer(model="llama3.2:1b", question="Q?", max_retries=1)
