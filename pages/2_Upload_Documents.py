"""Document upload and extraction page."""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from config.settings import get_settings
from src.documents.extractor import SUPPORTED_EXTENSIONS, extract_text_from_upload
from src.utils.exceptions import DocumentExtractionError, UnsupportedDocumentError
from src.utils.logging_config import get_logger

logger = get_logger("ui.upload")
settings = get_settings()

st.title("📄 Document Upload")
st.caption("Upload study materials (PDF, TXT, DOCX). Extraction is fully local.")

uploaded_files = st.file_uploader(
    "Choose one or more documents",
    type=["pdf", "txt", "docx"],
    accept_multiple_files=True,
    help="Supported: PDF, TXT, DOCX. Files are processed locally on this machine.",
)

col_a, col_b = st.columns([1, 1])
with col_a:
    save_to_disk = st.checkbox("Save uploaded copy to data/uploads/", value=True)
with col_b:
    clear_existing = st.button("Clear loaded documents", type="secondary")

if clear_existing:
    st.session_state["documents"] = []
    st.success("Cleared loaded documents.")
    st.rerun()

if uploaded_files:
    if st.button("Extract text from uploaded files", type="primary"):
        new_docs = []
        errors = []
        for uploaded in uploaded_files:
            try:
                text = extract_text_from_upload(uploaded.name, uploaded)
                record = {
                    "name": uploaded.name,
                    "text": text,
                    "chars": len(text),
                    "uploaded_at": datetime.now().isoformat(timespec="seconds"),
                }
                new_docs.append(record)

                if save_to_disk:
                    dest_dir = settings.user_data_dir / "uploads"
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    dest = dest_dir / Path(uploaded.name).name
                    # Re-read original bytes for saving (stream was consumed).
                    uploaded.seek(0)
                    dest.write_bytes(uploaded.read())
                    record["saved_path"] = str(dest)

                logger.info("Loaded document %s (%s chars)", uploaded.name, len(text))
            except (UnsupportedDocumentError, DocumentExtractionError) as exc:
                errors.append(f"{uploaded.name}: {exc}")
                logger.warning("Document extraction failed for %s: %s", uploaded.name, exc)
            except Exception as exc:  # defensive
                errors.append(f"{uploaded.name}: unexpected error: {exc}")
                logger.exception("Unexpected extraction error for %s", uploaded.name)

        if new_docs:
            # Replace by name to avoid duplicates when re-uploading.
            existing = {d["name"]: d for d in st.session_state.get("documents", [])}
            for doc in new_docs:
                existing[doc["name"]] = doc
            st.session_state["documents"] = list(existing.values())
            st.success(f"Extracted {len(new_docs)} document(s).")

        for err in errors:
            st.error(err)

st.divider()
st.subheader("Loaded documents")
docs = st.session_state.get("documents", [])
if not docs:
    st.info("No documents loaded yet. Upload files above to use them in AI Chat.")
else:
    for i, doc in enumerate(docs, start=1):
        with st.expander(f"{i}. {doc['name']} ({doc['chars']:,} characters)", expanded=False):
            st.write(f"Uploaded: {doc.get('uploaded_at', 'unknown')}")
            if doc.get("saved_path"):
                st.write(f"Saved copy: `{doc['saved_path']}`")
            preview = doc["text"][:3000]
            st.text_area(
                "Extracted text preview",
                value=preview + ("\n...[preview truncated]..." if len(doc["text"]) > len(preview) else ""),
                height=200,
                key=f"preview_{i}_{doc['name']}",
            )

st.caption(f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}.")
