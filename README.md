# Mark — Personal AI Assistant

**A locally powered AI assistant focused on productivity, intelligent workflows, and document generation.**

Mark is a personal AI assistant project designed to explore the practical use of large language models (LLMs), local AI inference, and automated workflows. The project focuses on bringing AI capabilities closer to the user's local development environment while exploring document creation and quality-focused PDF generation.

## ✨ Overview

Mark aims to provide a foundation for an AI-powered workspace where users can interact with language models and accomplish practical tasks through AI-assisted workflows.

The project explores local model integration, Python-based backend development, and automated PDF generation.

## 🚀 Key Features

- **Local AI Integration** — Powered by Ollama (`qwen3.5:4b` default chat, `qwen2.5-coder:7b` code engine).
- **Multi-Provider Web Research** — Cascading multi-tier search engine featuring SearXNG (primary), DuckDuckGo DDGS and HTML scraper, Wikipedia Search API, GDELT 2.0 Global News, Curated Tech RSS (BBC, Ars Technica, The Verge), and optional Brave Search API.
- **Deep Page Reading & Extraction** — Trafilatura article extraction engine with BeautifulSoup fallback, passage relevance reranking, token safeguards (2,000 tokens/URL), and prompt-injection sanitization.
- **Specialized Live Retrieval** — Zero-key Open-Meteo meteorological integration (live observations, feels-like, wind, rain probability, hourly/daily forecasts, sunrise/sunset) and authoritative embedded MCU hardware specification resolver (STM32, ESP32).
- **Factual & Mathematical Verification** — Automated claim extraction, cross-source independent domain corroboration, citation sanitization, deterministic safe AST-based arithmetic verification, and honest embedded firmware execution disclaimers.
- **Research-Grounded PDF Engine** — Staged outline and section generation with live research grounding, WeasyPrint styling, dynamic typography, and zero-placeholder guarantees.
- **Voice Pipeline & Transparent Progress** — Always-on voice with openWakeWord, Faster-Whisper transcription, Kokoro-82M TTS, real-time barge-in, and granular progress reporting (`searching_web`, `reading_sources`, `verifying_claims`, `creating_pdf`, `validating_pdf`).

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.10+ | Backend runtime and application logic |
| Ollama | Local LLM inference engine (`qwen3.5:4b`, `qwen2.5-coder:7b`) |
| SearXNG | Self-hosted open-source metasearch engine (primary web provider) |
| Trafilatura | High-precision web page article and text extraction |
| Open-Meteo | Real-time global meteorological observations and forecasts |
| WeasyPrint | HTML/CSS to print-grade PDF rendering engine |
| Kokoro-82M & openWakeWord | Ultra-low latency voice synthesis, acoustic spotting, and wake-word |
| Faster-Whisper | Local GPU/CPU speech-to-text transcription |

## 💻 Getting Started

### Prerequisites

Install the following software before running Mark:

- Python 3.10 or compatible (.venv provided)
- Ollama with required models (`qwen3.5:4b`, `qwen2.5-coder:7b`)
- GTK3 runtime (for WeasyPrint PDF generation on Windows)
- Docker (optional, for local SearXNG metasearch instance)

### 1. Configure Local AI Models

Ensure Ollama is running and download the models:

```bash
ollama pull qwen3.5:4b
ollama pull qwen2.5-coder:7b
```

### 2. (Optional) Run SearXNG Metasearch Engine

Mark includes a primary SearXNG provider. To run SearXNG locally via Docker:

```bash
docker run -d --name searxng -p 8080:8080 -v "%cd%\searxng:/etc/searxng" searxng/searxng:latest
```

*Note: If SearXNG is not running or unreachable, Mark automatically cascades to DuckDuckGo, Wikipedia, GDELT, and Curated RSS feeds without any disruption.*

You can also point Mark to any remote or existing SearXNG instance using the `SEARXNG_URL` environment variable in `.env`:

```env
SEARXNG_URL=http://localhost:8080
BRAVE_SEARCH_API_KEY=your_optional_brave_api_key_here
```

### 3. Run the Application

Start the Mark assistant server:

```powershell
.\.venv\Scripts\python.exe app.py
```

Mark will launch on `http://127.0.0.1:8765`.

## 🧪 Testing and Acceptance

Run the comprehensive research, verification, and regression test suites:

```powershell
# Master Acceptance Test Suite (Tests A through I)
.\.venv\Scripts\python.exe test_advanced_research_upgrade.py

# Web Pipeline & Scraping Suite
.\.venv\Scripts\python.exe test_web_pipeline.py

# System End-to-End Suite
.\.venv\Scripts\python.exe tests/test_system_e2e.py

- **Code Execution & Firmware Verification Suite**
```powershell
.\.venv\Scripts\python.exe test_code_execution_engine.py
```

## 🖥️ Mark 2.0 — Autonomous Personal AI Operator

Mark 2.0 expands the assistant into a full personal AI operating environment with an 11-screen dark web interface (`http://127.0.0.1:8765`), persistent SQLite state (`data/mark_state.db`), and controlled tool execution:

### Core Screens & Features
- **Dashboard** — Live greeting & clock, real task/deadline/automation stats, Today's Priorities, Daily Briefing, Quick Actions, and recent verified activity.
- **AI Chat** — Streaming responses, Whisper voice input, Kokoro TTS speech output, file attachments, markdown/code highlighting, model selector (Local Ollama / Gemini / ChatGPT / Collaborate), and a live step-by-step Execution panel.
- **My Tasks** — Persistent personal task & responsibility manager (`All`, `Today`, `Upcoming`, `Overdue`, `Completed`), List & Deadline Calendar views, dependencies, reminders, and natural-language sync with AI Chat.
- **Calendar** — Month, Week, and Day views combining local events, task deadlines, and optional Google Calendar OAuth2 sync.
- **Automations** — Running workflows, scheduled background jobs (APScheduler + SQLite restart recovery), Pause / Resume / Emergency Stop / Retry controls.
- **Desktop Control** — Interactive Windows session check, active window & UI Automation inspection, app shortcuts, window focus, and live screenshot capture.
- **Browser Operator** — Playwright-controlled Chrome/Edge sessions, tab management, navigation, extraction, downloads, and execution logs.
- **Files & Documents** — Search, preview (PDF/DOCX/XLSX/Text), download, Downloads folder organization, SHA-256 duplicate scanning, and PDF/DOCX/Excel report generation.
- **AI Models** — Live Ollama model management plus verified status & connectivity checks for ChatGPT (`OPENAI_API_KEY`), Gemini (`GEMINI_API_KEY`), and Groq (`GROQ_API_KEY`).
- **Activity History & Settings** — Filterable audit timeline, persistent memory editor, per-scope automation permissions, and `Ctrl+K` Global Command Palette.

### Mark 2.0 Test Suites
```powershell
.\.venv\Scripts\python.exe -m unittest tests\test_mark2_milestone1.py tests\test_mark2_milestone2.py tests\test_mark2_milestone3.py tests\test_mark2_milestone4_and_acceptance.py tests\test_mark2_http_api.py tests\test_mark2_ui_playwright.py tests\test_mark2_memory_management.py -v
```

### Memory & VRAM Conservation Controls
Mark includes adaptive RAM/VRAM management tailored for 16 GB RAM / 6 GB VRAM systems:
- **Warning vs Critical Memory Guard**: Warning (`< 1024 MB` free or `>= 90%` RAM) enables lightweight mode (`num_ctx` scaled down to `2048`–`4096`, bounded `keep_alive`); Critical (`< 350 MB` free or `>= 98%` RAM) triggers automatic GC + idle model unloading and keeps lightweight operator/diagnostics commands available.
- **Diagnostics & Cleanup APIs**: `GET /api/system/memory` reports RAM, GPU VRAM, Ollama RSS, active model status, Mark backend RSS, and thresholds; `POST /api/system/memory/free` and Settings / AI Models buttons free idle models immediately.
- **Startup Environment Flags**: `MARK_OLLAMA_KEEP_ALIVE=3m`, `MARK_PREWARM_WHISPER=0` (lazy-loads STT on first voice use), `MARK_WAKE_DEVICE=cpu` (preserves GPU VRAM for Ollama).

## 📁 Project Structure

```text
Mark/
├── app.py
├── backend/
│   └── pdf/
│       └── generator.py
├── test_pdf_creation.py
├── README.md
├── requirements.txt
└── .gitignore
```

*This is an illustrative structure based on known files. The actual repository may contain additional folders and files.*

## 🔒 Security and Privacy

- Never commit API keys, passwords, access tokens, or private configuration files.
- Keep environment-specific secrets in ignored `.env` files where applicable.
- Review third-party model and library requirements before installation.
- Verify what data is sent to external services when using online APIs.
- Local model inference can reduce reliance on external AI services, but privacy depends on the complete application architecture and configuration.

## 🗺️ Roadmap

Potential areas for future development include:

- Improving document generation quality and layout consistency.
- Expanding supported AI-assisted workflows.
- Improving error handling and automated testing.
- Strengthening configuration management and documentation.
- Exploring more capable local models and integrations.

These are development goals, not claims that the features are already implemented.

## 👨‍💻 Author

**Mohammed Ali**

- GitHub: [@MohammedAli2103](https://github.com/MohammedAli2103)
- LinkedIn: [Mohammed Ali](https://www.linkedin.com/in/mohammed-ali-1912a9379/)

## 📄 License

No license has been specified yet. Unless a license is added to the repository, others should not assume that they have permission to redistribute or reuse the project's code.

---

*Mark is an evolving personal AI assistant project built to explore local AI, software engineering, and practical automation.*