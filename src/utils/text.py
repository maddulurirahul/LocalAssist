"""Small text helpers."""

from __future__ import annotations

import re


_WHITESPACE_RE = re.compile(r"\s+")


def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace while preserving paragraph breaks lightly."""
    # Keep newlines meaningful but avoid huge gaps.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [ _WHITESPACE_RE.sub(" ", line).strip() for line in text.split("\n") ]
    # Drop empty lines runs but keep single blank lines.
    cleaned: list[str] = []
    for line in lines:
        if line:
            cleaned.append(line)
        elif cleaned and cleaned[-1] != "":
            cleaned.append("")
    return "\n".join(cleaned).strip()


def truncate_text(text: str, max_chars: int) -> str:
    """Truncate text to a maximum length with a clear marker."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 20].rstrip() + "\n[...truncated...]"
