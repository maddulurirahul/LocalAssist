# LocalAssist ? Offline AI Assistant with Multi-Model Benchmarking

LocalAssist is a local-first Python application that lets you upload study documents (PDF, TXT, DOCX), ask questions about them using local Ollama models, and benchmark three configured small models with the same fixed dataset and transparent, saved metrics.

## Table of Contents

- [Project Title and Introduction](#project-title-and-introduction)
- [What I Built](#what-i-built)
- [Technology Stack](#technology-stack)
- [Architecture Diagram](#architecture-diagram)
- [Project Structure](#project-structure)
- [Benchmarking Methodology](#benchmarking-methodology)
- [Actual Benchmark Results](#actual-benchmark-results)
- [What the Results Show](#what-the-results-show)
- [Important Measurement Notes and Limitations](#important-measurement-notes-and-limitations)
- [Installation and Setup](#installation-and-setup)
- [Running the Application](#running-the-application)
- [Running Tests](#running-tests)
- [Future Improvements](#future-improvements)
- [Conclusion](#conclusion)

## Project Title and Introduction

**LocalAssist** is an offline AI assistant and multi-model benchmarking project built with Python, Streamlit, and Ollama.

Offline AI assistants are useful when you want AI help on your own machine without sending prompts or document content to external AI APIs. This can be helpful for privacy-sensitive study notes, local experimentation, low-connectivity environments, and cost control. LocalAssist runs model inference locally through Ollama (`http://127.0.0.1:11434` by default) instead of using external AI APIs.

Because prompts and extracted document text are processed by the local Ollama runtime in this project setup, LocalAssist supports local-data processing advantages. This does **not** make absolute security guarantees: your machine, OS, local services, logs, and configuration still affect overall security.

## What I Built

The current project (as implemented in this repository) includes:

- **Offline AI assistant using Ollama** (local model inference through Ollama's HTTP API).
- **PDF, DOCX, and TXT document upload and text extraction** (local extraction).
- **Basic document-based question answering** by passing extracted document text as context to the selected local model.
- **Multiple local model selection** (configured model list) for chat/testing.
- **Structured output using Pydantic** (`answer`, `summary`, `confidence`, `reasoning_summary`).
- **Response validation and retry handling** for malformed JSON / invalid structured outputs (with controlled retry limits).
- **Multi-model benchmarking** across three local Ollama models using a fixed 40-question dataset.
- **Performance and answer-quality comparison** with saved metrics and a dashboard.
- **Downloadable benchmark reports** (saved run artifacts include JSON and CSV files).
- **Streamlit user interface** with seven pages.

The three configured benchmark models are:

- `llama3.2:1b`
- `gemma3:1b`
- `qwen2.5:1.5b`

## Technology Stack

Technologies used by the current project (versions shown where pinned/ranged in `requirements.txt`):

| Technology | Role in LocalAssist | Version (from `requirements.txt` / project) |
|---|---|---|
| Python | Core application language | 3.13.x (project target, per requirements comment) |
| Streamlit | Web UI / multi-page app | `streamlit>=1.41,<2` |
| Ollama | Local LLM runtime / inference API | Local runtime (API via `http://127.0.0.1:11434`) |
| Pydantic | Structured output schema/validation | `pydantic>=2.10,<3` |
| Pytest | Automated tests | `pytest>=8.3,<9` |
| Requests | HTTP client for Ollama API | `requests>=2.32,<3` |
| python-dotenv | `.env` loading / config support | `python-dotenv>=1.0,<2` |
| PyMuPDF (`pymupdf`) | PDF text extraction | `pymupdf>=1.25,<2` |
| python-docx | DOCX text extraction | `python-docx>=1.1,<2` |
| psutil | Process/system memory metrics | `psutil>=6.1,<7` |
| Pandas | Benchmark data handling/report tables | `pandas>=2.2,<3` |
| Plotly | Benchmark charts in dashboard | `plotly>=6.0,<7` |

## Architecture Diagram

```mermaid
flowchart LR
    U[User] --> ST[Streamlit Interface\napp.py]
    ST --> NAV[Application Pages\npages/1-7]

    NAV --> P2[Document Upload\npages/2_Upload_Documents.py]
    NAV --> P3[AI Chat\npages/3_AI_Chat.py]
    NAV --> P4[Model Selection\npages/4_Model_Selection.py]
    NAV --> P5[Benchmarking\npages/5_Benchmarking.py]
    NAV --> P6[Comparison Dashboard\npages/6_Comparison_Dashboard.py]
    NAV --> P7[Settings\npages/7_Settings.py]

    subgraph CORE[Core Modules]
      CFG[config/settings.py]
      AI[src/ai/ollama_client.py\nsrc/ai/schemas.py]
      DOC[src/documents/extractor.py]
      BM[src/benchmark/*\ndataset, runner, scoring,\nmetrics, storage, recommendation, report]
      UTL[src/utils/*\nlogging, json, exceptions, text]
    end

    P2 --> DOC
    P3 --> AI
    P3 --> DOC
    P4 --> AI
    P5 --> BM
    P6 --> BM
    P7 --> CFG
    P7 --> AI

    DOC --> CTX[Extracted document text\n(in-memory session context)]
    CTX --> P3

    subgraph WF1[Assistant Workflow]
      A1[Upload PDF/DOCX/TXT] --> A2[Local text extraction\nPyMuPDF / python-docx / text read]
      A2 --> A3[User asks question]
      A3 --> A4[Select local Ollama model]
      A4 --> A5[Local inference via Ollama API\nno external AI APIs]
      A5 --> A6[Pydantic structured output\nanswer/summary/confidence/reasoning_summary]
      A6 --> A7[Validation + controlled retries]
      A7 --> A8[Response shown in Streamlit chat]
    end

    subgraph WF2[Benchmark Workflow]
      B1[Fixed dataset\n40 questions, 6 categories] --> B2[Three configured Ollama models]
      B2 --> B3[Sequential execution\nwarm-up / measured runs / cooldown / unload]
      B3 --> B4[Collect responses + validation status]
      B4 --> B5[Measure performance\nresponse time, tokens/sec, RSS/system memory]
      B4 --> B6[Heuristic quality scoring\nauto_heuristic_v1]
      B5 --> B7[Save run artifacts\nJSON + CSV in data/benchmark_results/]
      B6 --> B7
      B7 --> B8[Comparison dashboard + recommendation view]
    end

    A4 -. uses .-> AI
    A5 -. local HTTP .-> OLLAMA[Local Ollama Server]
    B3 -. local HTTP .-> OLLAMA
    OLLAMA --> MODELS[llama3.2:1b\ngemma3:1b\nqwen2.5:1.5b]
```

## Project Structure

Current project structure (key files/folders; runtime caches/logs and local virtual environment contents omitted for readability):

```text
LocalAssist/
??? app.py
??? README.md
??? ARCHITECTURE.md
??? DECISIONS.md
??? requirements.txt
??? .env.example
??? .gitignore
??? config/
?   ??? settings.py
??? pages/
?   ??? 1_Home.py
?   ??? 2_Upload_Documents.py
?   ??? 3_AI_Chat.py
?   ??? 4_Model_Selection.py
?   ??? 5_Benchmarking.py
?   ??? 6_Comparison_Dashboard.py
?   ??? 7_Settings.py
??? scripts/
?   ??? run_benchmark.py
??? src/
?   ??? ai/
?   ?   ??? ollama_client.py
?   ?   ??? schemas.py
?   ??? benchmark/
?   ?   ??? dataset.py
?   ?   ??? metrics.py
?   ?   ??? recommendation.py
?   ?   ??? report.py
?   ?   ??? runner.py
?   ?   ??? scoring.py
?   ?   ??? storage.py
?   ??? documents/
?   ?   ??? extractor.py
?   ??? ui/
?   ?   ??? __init__.py
?   ??? utils/
?       ??? exceptions.py
?       ??? json_utils.py
?       ??? logging_config.py
?       ??? text.py
??? data/
?   ??? benchmark/
?   ?   ??? questions.json
?   ??? benchmark_results/
?   ?   ??? run_20261215_143520/   (actual saved benchmark run)
?   ??? uploads/                    (local uploaded/saved document copies)
??? tests/
    ??? test_benchmark_dataset.py
    ??? test_benchmark_runner.py
    ??? test_benchmark_scoring.py
    ??? test_benchmark_storage.py
    ??? test_config.py
    ??? test_extractor.py
    ??? test_json_utils.py
    ??? test_ollama_client.py
    ??? test_schemas.py
```

## Benchmarking Methodology

The benchmarking implementation uses a fixed local dataset and a sequential execution flow (no parallel model runs).

- **Dataset:** `data/benchmark/questions.json`
- **Fixed question count:** 40 questions
- **Question categories (6):** factual (7), conceptual (7), reasoning (7), summarization (7), explanation (6), extraction (6)
- **Models compared (3):** `llama3.2:1b`, `gemma3:1b`, `qwen2.5:1.5b`
- **Execution mode:** sequential (one model at a time), with configurable warm-up/measured runs, cooldown, and model unload (`keep_alive=0`)
- **Total measured records in the saved run:** 120 model-question records (40 questions ? 3 models ? 1 measured run)

Metrics and checks recorded by the benchmark runner include:

- **Response time** (wall-clock generation time per measured question)
- **Tokens per second** (from Ollama eval metrics when available; fallback logic exists in code)
- **Memory measurements** (process RSS baseline/peak/delta and system memory baseline/peak; sampled during generation)
- **Structured-output validation** (JSON/schema validation via Pydantic)
- **Retry and failure tracking** (retry counts, success/failure counts, validation rate)
- **Heuristic answer-quality scoring** (0-5 dimensions for correctness, relevance, completeness; overall average)

Quality scoring uses the project?s `auto_heuristic_v1` method (reference keywords/token-overlap heuristic). It is **not** a human evaluation and **not** a ground-truth factuality score.

## Actual Benchmark Results

**Actual saved run:** `run_20261215_143520`  
**Artifacts:** `data/benchmark_results/run_20261215_143520/` (`summary.json`, `model_summaries.json`, `records.json`, `records.csv`, `model_summaries.csv`)  
**Run settings (from saved summary):** `warmup_runs=1`, `measured_runs=1`, `max_retries=1`, `cooldown_seconds=5`, `temperature=0.2`, `num_predict=512`, `keep_alive=0`

| Metric | llama3.2:1b | gemma3:1b | qwen2.5:1.5b |
|---|---:|---:|---:|
| Average response time (seconds) | 13.9420 | 7.1160 | 7.0471 |
| Average tokens/second | 20.5643 | 28.4338 | 26.6449 |
| Peak process RSS (MB) | 47.12 | 47.25 | 47.45 |
| Average process RSS delta (MB) | 0.06 | 0.04 | 0.05 |
| Maximum process RSS delta (MB) | 0.24 | 0.07 | 0.07 |
| Peak system memory used (MB) | 11213.65 | 10876.83 | 10039.25 |
| Heuristic quality score (/5) | 1.225 | 2.234 | 2.842 |
| Structured output valid (%) | 55% | 100% | 100% |
| Successful responses | 22 | 40 | 40 |
| Failed responses | 18 | 0 | 0 |
| Total retries | 21 | 0 | 0 |

**Best observed results in this run (measured, not universal):**
- Fastest average response: **qwen2.5:1.5b** (7.0471 seconds)
- Highest average tokens/second: **gemma3:1b** (28.4338)
- Highest heuristic quality score: **qwen2.5:1.5b** (2.842/5)
- Best structured-output reliability in this run: **gemma3:1b** and **qwen2.5:1.5b** (100%)

No single model is claimed to be universally best. The results show tradeoffs and model behavior for this specific run and setup.

## What the Results Show

From the saved `run_20261215_143520` results:

- **Gemma3:1b** achieved the highest average generation speed (28.4338 tokens/second).
- **Qwen2.5:1.5b** achieved the highest heuristic quality score (2.842/5) and the lowest average response time (7.0471 seconds).
- **Gemma3:1b and Qwen2.5:1.5b** both achieved 100% structured-output validity in this run.
- **Llama3.2:1b** had more failed responses (18) and required retries (21 total), with 55% structured-output validity.

What this project achieved (based on actual implementation and saved artifacts):

- Built a working local AI assistant with document upload and basic document-based Q&A.
- Successfully tested three local models using the same fixed benchmark dataset.
- Collected 120 benchmark records (40 questions ? 3 models).
- Measured speed, memory, structured-output validation, retries, failures, and heuristic quality.
- Created a comparison mechanism (saved reports + dashboard/recommendation logic) to help choose a model based on measured behavior.

This README does **not** claim a measured improvement over a previous baseline because no comparable baseline measurement is established.

## Important Measurement Notes and Limitations

- **Heuristic quality scoring (`auto_heuristic_v1`)** is automatic (reference keywords/token overlap). It is not human evaluation and not ground truth.
- **Process RSS** is a Python-process memory proxy (`psutil` RSS for the running process), not total model memory consumption.
- **System memory usage** is reported separately and should not be attributed exclusively to the model (Ollama runs as a separate local process/service).
- **`model_load_time_seconds` was recorded as 0.0** in this saved run due to an earlier benchmark runner issue. The issue was documented, and a code fix exists for future runs (see project notes in `README` history / `ARCHITECTURE.md` notes). This does not change the other per-question metrics recorded in the run artifacts.
- **Scope of results:** these measurements represent this particular machine, configuration, dataset, and run settings. They are not universal model rankings.

## Installation and Setup

The steps below are written for **Windows PowerShell** and match the current project configuration.

### 1. Prerequisites

- Python 3.13.x (project target)
- Ollama installed locally
- Enough disk space for local models and benchmark artifacts
- Recommended: 16 GB RAM (benchmarking runs models sequentially)

### 2. Open the project directory

```powershell
cd D:\LocalAssist
```

### 3. Create or activate a virtual environment

If you already have the project `.venv` (this workspace does), activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If you need to create one:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 4. Install dependencies

```powershell
pip install -r requirements.txt
```

### 5. (Optional) Create a local `.env`

The app works with safe defaults from `config/settings.py`. If you want to override settings, copy the example file and edit it:

```powershell
Copy-Item .env.example .env
```

### 6. Start Ollama and pull the configured models

Make sure the Ollama service is running, then pull the three configured models:

```powershell
ollama pull llama3.2:1b
ollama pull gemma3:1b
ollama pull qwen2.5:1.5b
```

Verify installed models:

```powershell
ollama list
```

## Running the Application

Start the Streamlit app from the project root:

```powershell
cd D:\LocalAssist
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Streamlit will open in your browser (default: `http://localhost:8501`).

### Navigate the 7 application pages

1. **Home Dashboard** (`pages/1_Home.py`) ? project status and local environment summary.
2. **Document Upload** (`pages/2_Upload_Documents.py`) ? upload PDF/DOCX/TXT files and extract text locally.
3. **AI Chat** (`pages/3_AI_Chat.py`) ? ask questions using a selected local Ollama model; optionally include extracted document text as context.
4. **Model Selection** (`pages/4_Model_Selection.py`) ? view configured/installed models and select the active model.
5. **Model Benchmarking** (`pages/5_Benchmarking.py`) ? run/configure benchmark execution and inspect benchmark progress/results.
6. **Comparison Dashboard** (`pages/6_Comparison_Dashboard.py`) ? compare saved benchmark runs, metrics, charts, and recommendation output.
7. **Settings** (`pages/7_Settings.py`) ? view local configuration and diagnostics.

## Running Tests

Run the automated test suite from the project root:

```powershell
python -m pytest -q
```

Latest verified result in this workspace: **`43 passed`**.

## Future Improvements

- Improve answer-quality evaluation with human-reviewed test cases.
- Expand benchmark datasets (more questions/categories and harder prompts).
- Add more local models for comparison.
- Improve memory measurement accuracy (including clearer attribution of Ollama/server-side memory where feasible).
- Add more detailed benchmark visualizations and export options.

## Conclusion

LocalAssist demonstrates a practical local-first AI assistant workflow: document upload and extraction, local question answering with Ollama, structured/validated model outputs, and a reproducible multi-model benchmarking pipeline. The saved benchmark run (`run_20261215_143520`) provides concrete evidence of how the three configured models behaved on this machine across speed, memory, reliability, and heuristic quality metrics.
#   L o c a l A s s i s t  
 #   L o c a l A s s i s t  
 