"""Helpers for extracting and parsing JSON from model responses."""

from __future__ import annotations

import json
import re
from typing import Any


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from a model response.

    Handles plain JSON, fenced JSON blocks, and extra prose around the object.
    Raises ValueError when no valid JSON object can be found.
    """
    if not text or not text.strip():
        raise ValueError("Model response was empty; expected a JSON object.")

    candidates: list[str] = []
    stripped = text.strip()
    candidates.append(stripped)

    for match in _JSON_FENCE_RE.finditer(text):
        candidates.append(match.group(1).strip())

    # Also try the outermost {...} span to handle prose around JSON.
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(stripped[start : end + 1])

    seen: set[str] = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Could not parse a JSON object from the model response.")


def safe_json_dumps(data: Any) -> str:
    """Serialize data to readable JSON for prompts/logging."""
    return json.dumps(data, ensure_ascii=False, indent=2)
