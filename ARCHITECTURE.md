# LocalAssist Architecture

## Overview

LocalAssist is a modular, local-first Python application. The UI is built with Streamlit, local LLM inference is handled through Ollama's HTTP API, and document processing and benchmarking are separated into dedicated packages.

## Design goals

- **Local-only:** no external AI APIs for inference.
- **Modular:** UI, AI, document extraction, benchmarking, and utilities are isolated.
- **Reproducible benchmarking:** same dataset, same prompt structure, sequential model runs.
- **Safe on 16 GB RAM:** one model at a time; explicit unload and cooldown between models.
- **Transparent validation:** structured outputs validated with Pydantic; invalid outputs are never silently accepted.
- **Measured, not invented:** all reported values come from real runs and saved artifacts.

## Module layout

```text
app.py                     Streamlit entry point / navigation
config/settings.py         Environment-driven configuration
scripts/run_benchmark.py   CLI benchmark runner
pages/                     Streamlit pages (UI layer)
src/ai/                    Ollama client + Pydantic schemas
src/documents/             PDF/TXT/DOCX extraction
src/benchmark/             Benchmarking engine
  dataset.py               Dataset loading/validation
  metrics.py               psutil memory snapshots and deltas
  runner.py                Sequential benchmark execution
  scoring.py               Transparent rubric scoring
  storage.py               Unique run folders + JSON/CSV export
  recommendation.py        Weighted ranking and explanations
  report.py                UI helpers for saved runs
src/utils/                 Logging, exceptions, JSON/text helpers
tests/                     Unit/integration tests
data/                      Runtime artifacts (gitignored)
```

## Runtime flow (Phase 1)

1. User opens Streamlit app (`app.py`).
2. User uploads PDF/TXT/DOCX on Upload page.
3. `src/documents/extractor.py` extracts text locally (PyMuPDF / python-docx / text read).
4. User asks a question on AI Chat page.
5. `src/ai/ollama_client.py` builds a structured prompt (question + extracted context), calls local Ollama `/api/generate`.
6. Response JSON is extracted and validated against `src/ai/schemas.py` (`ModelAnswer`).
7. On invalid JSON/schema, the client retries with explicit validation feedback (max retries configurable).
8. UI displays answer + metadata (timing, tokens/sec, validation status, retry count).

## Benchmarking flow (Phase 2 - implemented)

1. `scripts/run_benchmark.py` or the Streamlit Benchmarking page creates a `BenchmarkRunner`.
2. `src/benchmark/dataset.py` loads and validates `data/benchmark/questions.json` (40 questions, 6 required categories).
3. Preflight checks Ollama connectivity and verifies every requested model exists. Missing models abort the run; no substitution occurs.
4. A unique run directory is created under `data/benchmark_results/` using a timestamp-based run ID. Existing runs are never overwritten.
5. For each configured model, **sequentially**:
   - record baseline process/system memory
   - run optional warm-up generations (not stored as measured records)
   - run each of the 40 questions with identical prompt structure via `OllamaClient.generate_structured_answer`
   - sample memory every 0.1 s during generation to capture peak RAM
   - measure wall time and use Ollama eval metrics for tokens/sec
   - validate output with Pydantic, retry invalid outputs up to the configured limit, and record status/retries
   - score the answer against the reference using the transparent rubric
   - unload the model (`keep_alive=0`) and wait the configured cooldown before the next model
6. Per-question JSON/CSV records and model-level summaries are saved incrementally after each model, so partial runs are still inspectable.
7. `src/benchmark/recommendation.py` computes a transparent weighted ranking from saved summaries.
8. Streamlit pages load saved runs only; charts and tables never use invented values.

## Actual verification note (Phase 2)

- Unit/integration tests use mocked Ollama responses (`pytest`) and do not require model inference.
- A real benchmark run is executed separately via `scripts/run_benchmark.py` or the Streamlit Benchmarking page.
- During verification, a local `llama3.2:1b` generation failure was observed at the Ollama runtime level (`llama-server process ... exit status 0xc0000409` / stack-buffer overrun). After restarting the Ollama server and re-pulling the model, a direct local API generation succeeded. This is recorded as an environment/runtime issue, not as fabricated benchmark data.

## Error handling & observability

- Custom exceptions in `src/utils/exceptions.py` separate connection, model, extraction, validation, and benchmark failures.
- Logging configured in `src/utils/logging_config.py` (console + file).
- UI surfaces actionable messages (e.g., missing model -> show `ollama pull ...`).
- Benchmark progress is reported through a callback used by both the CLI and Streamlit UI.

## Data/storage

- `data/uploads/` - optional saved document copies.
- `data/logs/` - application logs.
- `data/benchmark/questions.json` - fixed 40-question benchmark dataset.
- `data/benchmark_results/<run_id>/` - benchmark JSON/CSV run outputs.
- All `data/` contents are gitignored except when explicitly needed.
