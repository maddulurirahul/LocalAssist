"""Tests for document extraction."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.documents.extractor import extract_text_from_file
from src.utils.exceptions import DocumentExtractionError, UnsupportedDocumentError


def test_extract_txt(tmp_path: Path) -> None:
    p = tmp_path / "note.txt"
    p.write_text("Hello   world.\n\nThis is a test.", encoding="utf-8")
    text = extract_text_from_file(p)
    assert "Hello world." in text
    assert "This is a test." in text


def test_extract_docx(tmp_path: Path) -> None:
    from docx import Document

    p = tmp_path / "note.docx"
    doc = Document()
    doc.add_paragraph("LocalAssist test document.")
    doc.add_paragraph("Second paragraph.")
    doc.save(p)
    text = extract_text_from_file(p)
    assert "LocalAssist test document." in text
    assert "Second paragraph." in text


def test_unsupported_extension(tmp_path: Path) -> None:
    p = tmp_path / "note.md"
    p.write_text("# hi", encoding="utf-8")
    with pytest.raises(UnsupportedDocumentError):
        extract_text_from_file(p)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DocumentExtractionError):
        extract_text_from_file(tmp_path / "missing.pdf")


def test_empty_txt_raises(tmp_path: Path) -> None:
    p = tmp_path / "empty.txt"
    p.write_text("   \n\n  ", encoding="utf-8")
    with pytest.raises(DocumentExtractionError):
        extract_text_from_file(p)
