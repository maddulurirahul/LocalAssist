"""Local Ollama client used by the app and benchmark engine.

This module is the only place that talks to Ollama. It enforces:
- local-only inference (no external AI APIs)
- explicit model availability checks (no silent substitution)
- sequential use with optional unload between runs
- structured JSON output with validation and controlled retries
"""

from __future__ import annotations

import json
import time
from typing import Any, Optional

import psutil
import requests

from config.settings import Settings
from src.ai.schemas import ModelAnswer, ValidationStatus
from src.utils.exceptions import (
    LocalAssistError,
    ModelGenerationError,
    ModelNotFoundError,
    OllamaConnectionError,
    ValidationRetryExhaustedError,
)
from src.utils.json_utils import extract_json_object, safe_json_dumps
from src.utils.logging_config import get_logger

logger = get_logger("ai.ollama")


class OllamaClient:
    """Small wrapper around the Ollama HTTP API."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base_url = settings.ollama_base_url.rstrip("/")

    # ------------------------------------------------------------------
    # Connectivity / model management
    # ------------------------------------------------------------------
    def is_server_running(self) -> bool:
        """Return True when the Ollama server responds."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.ok
        except requests.RequestException:
            return False

    def list_models(self) -> list[str]:
        """Return model names available in the local Ollama instance."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=10)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise OllamaConnectionError(
                f"Could not connect to Ollama at {self.base_url}. "
                "Make sure Ollama is running (try: `ollama serve` or open the Ollama app)."
            ) from exc

        data = response.json()
        models = data.get("models", []) if isinstance(data, dict) else []
        names: list[str] = []
        for item in models:
            name = item.get("name") if isinstance(item, dict) else None
            if isinstance(name, str) and name:
                names.append(name)
        return names

    def verify_model_available(self, model_name: str) -> None:
        """Raise ModelNotFoundError if the requested model is not installed."""
        available = self.list_models()
        # Accept exact match or match without :latest suffix ambiguity.
        if model_name in available:
            return
        # Some Ollama versions show "name:tag" while user configured same; be strict but helpful.
        available_set = set(available)
        if model_name not in available_set:
            raise ModelNotFoundError(
                f"Model '{model_name}' is not available in Ollama. "
                f"Installed models: {available or 'none'}. "
                f"Install it with: `ollama pull {model_name}`. "
                "LocalAssist will not silently substitute a different model."
            )

    def verify_models_available(self, model_names: list[str]) -> dict[str, bool]:
        """Verify a list of models; returns a status map, raises on first missing."""
        available = set(self.list_models())
        status: dict[str, bool] = {}
        for name in model_names:
            status[name] = name in available
        missing = [name for name, ok in status.items() if not ok]
        if missing:
            raise ModelNotFoundError(
                "The following configured models are missing: "
                + ", ".join(missing)
                + f". Installed: {sorted(available) or ['none']}. "
                + "Install missing models with `ollama pull <name>`."
            )
        return status

    def unload_model(self, model_name: str) -> None:
        """Ask Ollama to unload a model from memory (best effort).

        This helps on 16 GB RAM machines when benchmarking sequentially.
        """
        try:
            requests.post(
                f"{self.base_url}/api/generate",
                json={"model": model_name, "prompt": "", "keep_alive": 0},
                timeout=30,
            )
            logger.info("Requested unload for model %s", model_name)
        except requests.RequestException as exc:
            # Non-fatal: unloading is an optimisation, not a correctness requirement.
            logger.warning("Could not unload model %s: %s", model_name, exc)

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def generate(
        self,
        *,
        model: str,
        prompt: str,
        system: str = "",
        temperature: Optional[float] = None,
        num_predict: Optional[int] = None,
        keep_alive: Optional[str | int] = None,
    ) -> dict[str, Any]:
        """Call Ollama /api/generate and return the parsed JSON response plus metrics."""
        self.verify_model_available(model)

        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": self.settings.ollama_keep_alive if keep_alive is None else keep_alive,
            "options": {
                "temperature": self.settings.ollama_temperature if temperature is None else temperature,
                "num_predict": self.settings.ollama_num_predict if num_predict is None else num_predict,
            },
        }
        if system:
            payload["system"] = system

        start = time.perf_counter()
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.settings.ollama_generate_timeout,
            )
        except requests.ConnectionError as exc:
            raise OllamaConnectionError(
                f"Could not connect to Ollama at {self.base_url}. Is Ollama running?"
            ) from exc
        except requests.Timeout as exc:
            raise ModelGenerationError(
                f"Model '{model}' timed out after {self.settings.ollama_generate_timeout}s."
            ) from exc
        except requests.RequestException as exc:
            raise ModelGenerationError(f"Request to Ollama failed: {exc}") from exc

        elapsed = time.perf_counter() - start
        if not response.ok:
            # Try to surface Ollama's error message.
            detail = response.text[:500]
            if response.status_code == 404:
                raise ModelNotFoundError(
                    f"Ollama could not find model '{model}'. "
                    "Do not substitute models automatically; install it with `ollama pull "
                    + model
                    + "`."
                )
            raise ModelGenerationError(
                f"Ollama returned HTTP {response.status_code} for model '{model}': {detail}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise ModelGenerationError(f"Ollama returned non-JSON data: {response.text[:300]}") from exc

        # Attach measured timing (wall clock) so callers have a consistent metric.
        data["_wall_time_seconds"] = elapsed
        data["_tokens_per_second"] = compute_tokens_per_second(data, elapsed)
        return data

    def generate_structured_answer(
        self,
        *,
        model: str,
        question: str,
        context: str = "",
        max_retries: int = 2,
        keep_alive: Optional[str | int] = None,
    ) -> dict[str, Any]:
        """Generate an answer and validate it against the ModelAnswer schema.

        Retries on invalid JSON / schema errors with explicit feedback.
        Never silently accepts invalid output.
        """
        system = build_structured_system_prompt()
        prompt = build_structured_user_prompt(question=question, context=context)

        last_error: Optional[str] = None
        last_raw: str = ""
        attempts = 0
        total_time = 0.0
        total_tps_samples: list[float] = []

        for attempt in range(max_retries + 1):
            attempts = attempt
            current_prompt = prompt
            if last_error:
                current_prompt = (
                    prompt
                    + "\n\nYour previous response was invalid.\n"
                    + f"Validation error: {last_error}\n"
                    + "Return ONLY a corrected JSON object matching the schema."
                )

            raw_response = ""
            try:
                response = self.generate(
                    model=model,
                    prompt=current_prompt,
                    system=system,
                    keep_alive=keep_alive,
                )
                total_time += float(response.get("_wall_time_seconds", 0.0) or 0.0)
                tps = float(response.get("_tokens_per_second", 0.0) or 0.0)
                if tps > 0:
                    total_tps_samples.append(tps)
                raw_response = str(response.get("response", "") or "")
                last_raw = raw_response

                if not raw_response.strip():
                    last_error = "Empty response."
                    continue

                parsed = extract_json_object(raw_response)
                validated = ModelAnswer.model_validate(parsed)
                return {
                    "parsed": validated.model_dump(),
                    "raw_response": raw_response,
                    "validation_status": ValidationStatus.VALID.value,
                    "retry_count": attempt,
                    "processing_time": total_time,
                    "tokens_per_second": (sum(total_tps_samples) / len(total_tps_samples)) if total_tps_samples else 0.0,
                    "error": None,
                }
            except ValueError as exc:
                last_error = f"Invalid JSON: {exc}"
                logger.warning("Model %s returned invalid JSON (attempt %s): %s", model, attempt + 1, exc)
            except LocalAssistError:
                # Connection/model/server failures are not schema failures. Propagate them.
                raise
            except Exception as exc:  # pydantic ValidationError or other parse issue
                # Distinguish common pydantic errors for reporting.
                err_text = str(exc)
                if "validation error" in err_text.lower() or "field required" in err_text.lower():
                    last_error = f"Schema validation failed: {err_text}"
                else:
                    last_error = f"Schema/type error: {err_text}"
                logger.warning("Model %s schema validation failed (attempt %s): %s", model, attempt + 1, exc)

        # Exhausted retries.
        status = ValidationStatus.SCHEMA_INVALID.value
        if last_error and last_error.lower().startswith("invalid json"):
            status = ValidationStatus.INVALID_JSON.value
        elif last_error == "Empty response.":
            status = ValidationStatus.EMPTY_RESPONSE.value

        return {
            "parsed": {
                "answer": "",
                "summary": "",
                "confidence": 0.0,
                "reasoning_summary": "",
            },
            "raw_response": last_raw,
            "validation_status": status,
            "retry_count": attempts,
            "processing_time": total_time,
            "tokens_per_second": (sum(total_tps_samples) / len(total_tps_samples)) if total_tps_samples else 0.0,
            "error": f"Validation failed after {max_retries + 1} attempt(s). {last_error}",
        }


# ----------------------------------------------------------------------
# Prompt helpers
# ----------------------------------------------------------------------

def build_structured_system_prompt() -> str:
    """System prompt that requests strict JSON output."""
    return (
        "You are LocalAssist, a local offline assistant. "
        "Answer using only the provided context when context is given. "
        "If the context is insufficient, say so clearly in the answer. "
        "Return ONLY a valid JSON object with exactly these keys: "
        "answer, summary, confidence, reasoning_summary. "
        "Rules: confidence must be a number between 0 and 1. "
        "reasoning_summary must be a short user-facing explanation and must NOT include private chain-of-thought. "
        "Do not wrap the JSON in markdown fences. Do not add extra keys."
    )


def build_structured_user_prompt(*, question: str, context: str = "") -> str:
    """Build the user prompt for structured Q&A."""
    context_block = context.strip() if context.strip() else "(No document context provided.)"
    schema_example = {
        "answer": "Your direct answer.",
        "summary": "One or two sentence summary.",
        "confidence": 0.0,
        "reasoning_summary": "Brief explanation of the basis for the answer.",
    }
    return (
        f"Question:\n{question.strip()}\n\n"
        f"Context:\n{context_block}\n\n"
        "Respond with JSON only. Example shape:\n"
        f"{safe_json_dumps(schema_example)}"
    )


def compute_tokens_per_second(response: dict[str, Any], wall_time_seconds: float) -> float:
    """Compute tokens/second from Ollama response metrics.

    Primary metric: eval_count / eval_duration (Ollama nanoseconds), which
    measures generation throughput. Fallback: eval_count / wall_time_seconds.
    Returns 0.0 when metrics are unavailable.
    """
    eval_count = response.get("eval_count")
    eval_duration = response.get("eval_duration")  # nanoseconds
    try:
        if eval_count and eval_duration and float(eval_duration) > 0:
            return float(eval_count) / (float(eval_duration) / 1_000_000_000)
        if eval_count and wall_time_seconds > 0:
            return float(eval_count) / float(wall_time_seconds)
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0
    return 0.0


def get_process_memory_mb() -> float:
    """Return current process RSS memory in MB."""
    process = psutil.Process()
    return process.memory_info().rss / (1024 * 1024)
