"""Tests for JSON extraction helpers."""

from __future__ import annotations

import pytest

from src.utils.json_utils import extract_json_object


def test_extract_plain_json() -> None:
    obj = extract_json_object('{"answer":"ok","summary":"s","confidence":0.5,"reasoning_summary":"r"}')
    assert obj["answer"] == "ok"


def test_extract_fenced_json() -> None:
    text = """Here you go:\n```json\n{\"a\": 1}\n```\n"""
    assert extract_json_object(text) == {"a": 1}


def test_extract_json_with_surrounding_text() -> None:
    text = "Sure! {\"x\": 2, \"y\": \"z\"} Thanks."
    assert extract_json_object(text)["x"] == 2


def test_extract_json_raises_on_missing() -> None:
    with pytest.raises(ValueError):
        extract_json_object("no json here")


def test_extract_json_raises_on_empty() -> None:
    with pytest.raises(ValueError):
        extract_json_object("")
