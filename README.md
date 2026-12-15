# LocalAssist — Offline AI Assistant with Multi-Model Benchmarking

**A local-first AI assistant built with Python, Streamlit, and Ollama, featuring document-based question answering, structured AI responses, and multi-model performance benchmarking.**

---

## 1. Project Overview

LocalAssist is an offline AI assistant that allows users to interact with locally running Large Language Models (LLMs) through Ollama.

Users can upload study documents, ask questions about their content, select different local models, and compare model performance through a benchmarking system.

Unlike applications that depend on external AI APIs, LocalAssist processes prompts and extracted document content through a locally running Ollama instance.

### Why LocalAssist?

- **Privacy-focused:** Document content and prompts are processed locally through Ollama.
- **Offline inference:** No external AI API is required for model inference.
- **Model comparison:** Evaluate three local models using the same benchmark dataset.
- **Structured responses:** Validate AI-generated outputs using Pydantic.
- **Performance analysis:** Compare response time, generation speed, memory measurements, reliability, and heuristic quality.

> Local processing does not guarantee complete security. Overall security also depends on the operating system, local services, machine configuration, and application environment.

---

## 2. Key Features

### AI Assistant
- Local AI inference using Ollama.
- Interactive Streamlit chat interface.
- Selection between configured local models.
- Structured responses using Pydantic.
- Response validation and controlled retry handling.

### Document Processing
- Upload PDF, DOCX, and TXT documents.
- Extract document text locally.
- Ask questions using extracted document content as context.
- Keep document context available during the application session.

### Multi-Model Benchmarking
- Compare three local Ollama models.
- Use a fixed dataset of 40 questions.
- Evaluate six question categories.
- Execute benchmarks sequentially.
- Measure response time and tokens per second.
- Collect process and system memory measurements.
- Track successful responses, failures, retries, and structured-output validity.
- Calculate heuristic answer-quality scores.

### Reports and Visualization
- Save benchmark results in JSON and CSV formats.
- Compare model performance through a dashboard.
- View benchmark metrics and recommendations.
- Inspect saved benchmark runs.

---

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.13.x | Core programming language |
| Streamlit | Web application interface |
| Ollama | Local LLM runtime |
| Pydantic | Structured output and validation |
| Requests | Ollama HTTP communication |
| Pytest | Automated testing |
| PyMuPDF | PDF text extraction |
| python-docx | DOCX text extraction |
| python-dotenv | Environment configuration |
| psutil | Memory measurements |
| Pandas | Benchmark data processing |
| Plotly | Dashboard visualizations |

---

## 4. Architecture

LocalAssist follows a modular architecture that separates the user interface, AI engine, document processing, benchmarking, and utility components.

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Application]

    UI --> DOC[Document Processing]
    UI --> CHAT[AI Chat]
    UI --> MODEL[Model Selection]
    UI --> BENCH[Benchmarking]
    UI --> DASH[Comparison Dashboard]
    UI --> SETTINGS[Settings]

    DOC --> EXTRACT[PDF / DOCX / TXT Extraction]
    EXTRACT --> CONTEXT[Extracted Document Context]

    CHAT --> OLLAMA[Local Ollama Server]
    CONTEXT --> CHAT
    MODEL --> OLLAMA

    OLLAMA --> LLM[Local Language Models]
    LLM --> STRUCT[Pydantic Validation]
    STRUCT --> RETRY[Controlled Retry Handling]
    RETRY --> CHAT

    BENCH --> DATASET[Fixed 40-Question Dataset]
    DATASET --> RUNNER[Sequential Benchmark Runner]
    RUNNER --> OLLAMA
    RUNNER --> METRICS[Performance and Quality Metrics]
    METRICS --> STORAGE[JSON / CSV Result Storage]
    STORAGE --> DASH

    SETTINGS --> CONFIG[Application Configuration]
```

### Assistant Workflow

1. Upload a PDF, DOCX, or TXT document.
2. Extract its text locally.
3. Open the AI Chat page.
4. Select a local Ollama model.
5. Ask questions about the document.
6. Send the extracted text as context to the model.
7. Validate the structured response using Pydantic.
8. Display the response in the Streamlit interface.

### Benchmarking Workflow

1. Load the fixed benchmark dataset.
2. Select the three configured models.
3. Execute benchmark runs sequentially.
4. Collect model responses.
5. Measure performance and memory metrics.
6. Validate structured outputs.
7. Calculate heuristic quality scores.
8. Save results in JSON and CSV formats.
9. Display comparisons in the dashboard.

---

## 5. Project Structure

```text
LocalAssist/
│
├── app.py
├── README.md
├── ARCHITECTURE.md
├── DECISIONS.md
├── requirements.txt
├── .env.example
├── .gitignore
│
├── config/
│   ├── __init__.py
│   └── settings.py
│
├── pages/
│   ├── 1_Home.py
│   ├── 2_Upload_Documents.py
│   ├── 3_AI_Chat.py
│   ├── 4_Model_Selection.py
│   ├── 5_Benchmarking.py
│   ├── 6_Comparison_Dashboard.py
│   └── 7_Settings.py
│
├── scripts/
│   └── run_benchmark.py
│
├── src/
│   ├── ai/
│   │   ├── __init__.py
│   │   ├── ollama_client.py
│   │   └── schemas.py
│   │
│   ├── benchmark/
│   │   ├── __init__.py
│   │   ├── dataset.py
│   │   ├── metrics.py
│   │   ├── recommendation.py
│   │   ├── report.py
│   │   ├── runner.py
│   │   ├── scoring.py
│   │   └── storage.py
│   │
│   ├── documents/
│   │   ├── __init__.py
│   │   └── extractor.py
│   │
│   ├── ui/
│   │   └── __init__.py
│   │
│   └── utils/
│       ├── __init__.py
│       ├── exceptions.py
│       ├── json_utils.py
│       ├── logging_config.py
│       └── text.py
│
└── tests/
    ├── __init__.py
    ├── test_benchmark_dataset.py
    ├── test_benchmark_recommendation.py
    ├── test_benchmark_runner.py
    ├── test_benchmark_scoring.py
    ├── test_benchmark_storage.py
    ├── test_config.py
    ├── test_extractor.py
    ├── test_json_utils.py
    ├── test_ollama_client.py
    └── test_schemas.py
```

*Runtime data, benchmark artifacts, local model caches, and the virtual environment are excluded from this source-code overview.*

---

## 6. Models Compared

The benchmarking system currently evaluates three configured Ollama models:

| Model | Model Size |
|---|---:|
| `llama3.2:1b` | 1B |
| `gemma3:1b` | 1B |
| `qwen2.5:1.5b` | 1.5B |

All three models are evaluated using the same fixed dataset and sequential execution workflow.

---

## 7. Benchmarking Methodology

### Dataset

| Category | Number of Questions |
|---|---:|
| Factual | 7 |
| Conceptual | 7 |
| Reasoning | 7 |
| Summarization | 7 |
| Explanation | 6 |
| Extraction | 6 |
| **Total** | **40** |

### Execution Configuration

- Dataset: `data/benchmark/questions.json`
- Models: 3
- Questions: 40
- Execution: Sequential
- Warm-up runs: 1
- Measured runs: 1
- Cooldown: 5 seconds
- Maximum retries: 1
- Temperature: 0.2
- Maximum generated tokens: 512
- Model unload setting: `keep_alive=0`

The saved benchmark run contains **120 model-question records** (40 questions × 3 models × 1 measured run).

### Metrics Evaluated

| Metric | Description |
|---|---|
| Response Time | Average time taken to generate a response |
| Tokens per Second | Average generation speed |
| Process RSS | Python process memory measurements |
| System Memory | Overall system memory measurements |
| Quality Score | Automatic heuristic score out of 5 |
| Structured Validity | Percentage of responses passing schema validation |
| Success Rate | Number of successful responses |
| Failure Count | Number of unsuccessful responses |
| Retry Count | Number of retries performed |

---

## 8. Actual Benchmark Results

**Saved benchmark run:** `run_20261215_143520`

The following results are taken from the actual saved benchmark artifacts.

| Metric | llama3.2:1b | gemma3:1b | qwen2.5:1.5b |
|---|---:|---:|---:|
| Average Response Time (s) | 13.9420 | 7.1160 | 7.0471 |
| Average Tokens/sec | 20.5643 | 28.4338 | 26.6449 |
| Peak Process RSS (MB) | 47.12 | 47.25 | 47.45 |
| Average Process RSS Delta (MB) | 0.06 | 0.04 | 0.05 |
| Maximum Process RSS Delta (MB) | 0.24 | 0.07 | 0.07 |
| Peak System Memory Used (MB) | 11213.65 | 10876.83 | 10039.25 |
| Heuristic Quality Score (/5) | 1.225 | 2.234 | 2.842 |
| Structured Output Validity | 55% | 100% | 100% |
| Successful Responses | 22 | 40 | 40 |
| Failed Responses | 18 | 0 | 0 |
| Total Retries | 21 | 0 | 0 |

### Benchmark Highlights

| Category | Best Observed Model | Result |
|---|---|---|
| Fastest Average Response | Qwen2.5:1.5b | 7.0471 seconds |
| Highest Generation Speed | Gemma3:1b | 28.4338 tokens/sec |
| Highest Heuristic Quality | Qwen2.5:1.5b | 2.842/5 |
| Structured Output Reliability | Gemma3:1b and Qwen2.5:1.5b | 100% |

### What Do These Results Show?

- **Qwen2.5:1.5b** achieved the lowest average response time and highest heuristic quality score in this run.
- **Gemma3:1b** achieved the highest average generation speed.
- Both Gemma3:1b and Qwen2.5:1.5b achieved 100% structured-output validity.
- **Llama3.2:1b** had more failed responses and required more retries in this particular run.

These results demonstrate that model performance involves trade-offs between speed, response quality, and reliability.

No model is claimed to be universally best.

---

## 9. Measurement Notes and Limitations

Benchmark results should be interpreted within the context of the test environment.

- **Heuristic quality:** The `auto_heuristic_v1` scoring method uses reference keywords and token overlap. It is not human evaluation or a ground-truth factuality measurement.
- **Process memory:** RSS measures the Python process and does not represent total Ollama model memory.
- **System memory:** System memory measurements include other processes and cannot be attributed exclusively to Ollama.
- **Model load time:** `model_load_time_seconds` was recorded as `0.0` in this saved run because of an earlier benchmark runner issue. A code fix exists for future runs.
- **Test environment:** Results depend on the machine, operating system, model versions, dataset, and benchmark configuration.
- **Run count:** Each question was measured once per model in this saved run. Additional runs would help assess consistency.

---

## 10. Installation and Setup

### Prerequisites

- Windows 10/11
- Python 3.13.x
- Ollama installed locally
- Sufficient disk space for models and benchmark data
- Recommended RAM: 16 GB

### Step 1: Clone the Repository

```powershell
git clone <https://github.com/maddulurirahul/LocalAssist>
cd LocalAssist
```

### Step 2: Create a Virtual Environment

```powershell
py -3.13 -m venv .venv
```

### Step 3: Activate the Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5: Configure Environment Variables (Optional)

```powershell
Copy-Item .env.example .env
```

The application can use default configuration values without a custom `.env` file.

### Step 6: Download the Ollama Models

Make sure Ollama is installed and running.

```powershell
ollama pull llama3.2:1b
ollama pull gemma3:1b
ollama pull qwen2.5:1.5b
```

Verify the installed models:

```powershell
ollama list
```

---

## 11. Running the Application

From the project root, activate the virtual environment and run:

```powershell
streamlit run app.py
```

The application will be available at:

`http://localhost:8501`

### Application Pages

| Page | Functionality |
|---|---|
| Home Dashboard | Application overview and environment status |
| Document Upload | Upload and extract PDF, DOCX, and TXT documents |
| AI Chat | Ask questions using local Ollama models |
| Model Selection | View and select configured models |
| Benchmarking | Configure and execute model benchmarks |
| Comparison Dashboard | Compare saved benchmark results |
| Settings | View application configuration and diagnostics |

---

## 12. Running Tests

Run the automated test suite:

```powershell
python -m pytest -q
```

**Latest verified result: 43 tests passed.**

The tests cover configuration, document extraction, Ollama communication, structured output, benchmarking, scoring, and result storage.

---

## 13. Future Improvements

Potential future enhancements include:

- Expand the benchmark dataset with more questions and categories.
- Introduce human-reviewed answer-quality evaluation.
- Evaluate additional local Ollama models.
- Improve memory measurement and Ollama process attribution.
- Add more detailed benchmarking visualizations.
- Improve benchmark reproducibility through repeated measured runs.

---

## 14. Key Learning Outcomes

Building LocalAssist provided practical experience with:

- Running and integrating local LLMs using Ollama.
- Building multi-page Python applications with Streamlit.
- Processing PDF, DOCX, and TXT documents.
- Designing structured AI outputs using Pydantic.
- Implementing response validation and retry handling.
- Designing repeatable multi-model benchmarking workflows.
- Collecting performance and memory measurements.
- Saving and comparing benchmark results.
- Writing automated tests for an AI application.

---

## 15. Conclusion

LocalAssist demonstrates how to build a practical offline AI assistant using locally hosted language models.

It combines document processing, local question answering, structured response validation, and multi-model benchmarking into one modular Python application.

The saved benchmark results provide a practical comparison of three small Ollama models across response speed, memory measurements, structured-output reliability, and heuristic quality.

**The primary goal of LocalAssist is to demonstrate practical skills in local AI development, LLM integration, and model performance evaluation.**

---

**Project:** LocalAssist — Offline AI Assistant with Multi-Model Benchmarking  
**Built with:** Python · Streamlit · Ollama · Pydantic  
**Inference:** Local Ollama models  
**Testing:** Pytest (43 passed)
