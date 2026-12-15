# Design Decisions

## 1. Local-only inference via Ollama
- **Decision:** Use Ollama HTTP API (`/api/tags`, `/api/generate`) for all LLM inference.
- **Why:** Meets the hard requirement of no external AI APIs; simple local setup on Windows; supports model management and unload (`keep_alive=0`).
- **Tradeoff:** Depends on Ollama service availability and local hardware performance.

## 2. Small configurable models
- **Decision:** Default benchmark models are `llama3.2:1b`, `gemma3:1b`, `qwen2.5:1.5b`, configurable via `.env`.
- **Why:** Fit 16 GB RAM / CPU-only constraints; fast enough for iterative benchmarking.
- **Tradeoff:** Smaller models may be less accurate; this is exactly what the benchmark measures.

## 3. Sequential benchmarking and explicit unload
- **Decision:** Never run multiple models at once; run one model at a time, unload after each, and wait a configurable cooldown before the next.
- **Why:** Prevents RAM spikes on 16 GB systems and keeps measurements fair.
- **Tradeoff:** Longer total benchmark runtime.

## 4. No silent model substitution
- **Decision:** If a configured model is missing, raise a clear error with install instructions.
- **Why:** Silent substitution would invalidate benchmark comparability.
- **Tradeoff:** User must pull required models before running.

## 5. Pydantic-validated structured outputs
- **Decision:** Require JSON responses matching a Pydantic schema (`answer`, `summary`, `confidence`, `reasoning_summary`) and validate every response.
- **Why:** Makes model outputs comparable and machine-checkable across models.
- **Tradeoff:** Small models may fail schema more often; retries and failure reporting are required.

## 6. Controlled retries, never silent acceptance
- **Decision:** On invalid JSON/schema, retry with explicit feedback up to `BENCHMARK_MAX_RETRIES`; record failure status if still invalid.
- **Why:** Improves robustness while preserving measurement integrity.
- **Tradeoff:** Retries increase latency; retry count is recorded and included in timing.

## 7. Streamlit multi-page UI
- **Decision:** Use Streamlit `st.navigation`/`st.Page` with separate page files.
- **Why:** Fast to build, beginner-friendly, clear separation of concerns for the required pages.
- **Tradeoff:** Less customizable than a full frontend framework, but adequate for a local portfolio app.

## 8. Basic context in Phase 1 chat
- **Decision:** Phase 1 passes extracted document text as context directly (simple truncation/concatenation), not vector retrieval.
- **Why:** Delivers a working local document Q&A flow with minimal complexity and keeps behavior transparent.
- **Tradeoff:** Context is limited by prompt size and not retrieval-optimized.

## 9. Transparent scoring instead of LLM judge
- **Decision:** Score correctness, relevance, and completeness with a deterministic 0-5 rubric based on reference keywords and token overlap. Store every answer/reference pair and a human-review block.
- **Why:** Avoids opaque or self-referential judging; makes results reproducible and human-reviewable.
- **Tradeoff:** Heuristic scores may miss semantic equivalence; human review is recommended for final conclusions.

## 10. Fixed 40-question dataset with required categories
- **Decision:** Store the dataset as JSON with 40 questions across factual, conceptual, reasoning, summarization, explanation, and extraction categories. Validate IDs/categories/fields before every run.
- **Why:** Ensures all models receive the same questions and makes reproducibility auditable.
- **Tradeoff:** Adding questions requires updating the JSON file and re-running benchmarks.

## 11. Unique, incremental result folders
- **Decision:** Save every run to a timestamped unique folder with `summary.json`, `records.json`, `records.csv`, `model_summaries.json`, and `model_summaries.csv`.
- **Why:** Prevents accidental overwrites and allows inspection of partial/failed runs.
- **Tradeoff:** More folders over time; users can archive old runs manually.

## 12. Separate process and system memory reporting
- **Decision:** Report process RSS as the primary per-run memory proxy and system memory separately, with explicit labels.
- **Why:** Ollama runs as a separate service; reporting system RAM as "model memory" would be misleading.
- **Tradeoff:** Process RSS does not include the Ollama server process memory; the UI/docs state this clearly.

## 13. Configurable weighted recommendation, no winner on incomplete data
- **Decision:** Use configurable quality/speed/memory/reliability weights and mark recommendation `incomplete` when required data is missing.
- **Why:** Makes the recommendation explainable and avoids false confidence from partial runs.
- **Tradeoff:** Weights are subjective; the dashboard exposes them for adjustment.
