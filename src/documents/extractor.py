"""Document text extraction for PDF, TXT, and DOCX files.

All processing is local. No document content is sent to external services.
"""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

from src.utils.exceptions import DocumentExtractionError, UnsupportedDocumentError
from src.utils.logging_config import get_logger
from src.utils.text import normalize_whitespace

logger = get_logger("documents.extractor")

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


def extract_text_from_file(path: str | Path) -> str:
    """Extract text from a supported document path."""
    path = Path(path)
    if not path.exists():
        raise DocumentExtractionError(f"File not found: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDocumentError(
            f"Unsupported file type '{suffix}'. Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    try:
        if suffix == ".pdf":
            text = _extract_pdf(path)
        elif suffix == ".txt":
            text = _extract_txt(path)
        elif suffix == ".docx":
            text = _extract_docx(path)
        else:  # pragma: no cover - guarded above
            raise UnsupportedDocumentError(f"Unsupported file type: {suffix}")
    except (UnsupportedDocumentError, DocumentExtractionError):
        raise
    except Exception as exc:
        logger.exception("Failed to extract text from %s", path)
        raise DocumentExtractionError(f"Could not extract text from '{path.name}': {exc}") from exc

    cleaned = normalize_whitespace(text)
    if not cleaned:
        raise DocumentExtractionError(
            f"No readable text was extracted from '{path.name}'. "
            "The file may be empty or scanned without selectable text."
        )
    logger.info("Extracted %s characters from %s", len(cleaned), path.name)
    return cleaned


def extract_text_from_upload(filename: str, file_obj: BinaryIO) -> str:
    """Extract text from an uploaded file-like object.

    The upload is saved to a temporary location under data/uploads by the caller
    when persistence is needed; this function also supports direct extraction by
    using a transient temp file.
    """
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDocumentError(
            f"Unsupported file type '{suffix}'. Supported: PDF, TXT, DOCX."
        )

    # Read bytes once.
    try:
        data = file_obj.read()
    except Exception as exc:
        raise DocumentExtractionError(f"Could not read uploaded file '{filename}': {exc}") from exc

    if not data:
        raise DocumentExtractionError(f"Uploaded file '{filename}' is empty.")

    # Write to a temp file beside uploads so libraries that need paths work.
    from config.settings import get_settings

    settings = get_settings()
    temp_dir = settings.user_data_dir / "uploads" / "_tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name.replace("\\", "_").replace("/", "_")
    temp_path = temp_dir / safe_name
    try:
        temp_path.write_bytes(data)
        return extract_text_from_file(temp_path)
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _extract_pdf(path: Path) -> str:
    import fitz  # PyMuPDF

    parts: list[str] = []
    with fitz.open(path) as doc:
        for page_num, page in enumerate(doc, start=1):
            page_text = page.get_text("text") or ""
            if page_text.strip():
                parts.append(f"[Page {page_num}]\n{page_text}")
    return "\n\n".join(parts)


def _extract_txt(path: Path) -> str:
    # Try utf-8 first, then fall back to common Windows encoding.
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="cp1252", errors="replace")


def _extract_docx(path: Path) -> str:
    from docx import Document

    document = Document(str(path))
    parts: list[str] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            parts.append(text)

    # Also capture text inside tables (common in study notes).
    for table in document.tables:
        for row in table.rows:
            row_text = [cell.text.strip() for cell in row.cells if cell.text and cell.text.strip()]
            if row_text:
                # Deduplicate adjacent identical cells (python-docx repeats merged cells).
                deduped: list[str] = []
                for cell_text in row_text:
                    if not deduped or deduped[-1] != cell_text:
                        deduped.append(cell_text)
                parts.append(" | ".join(deduped))
    return "\n".join(parts)
