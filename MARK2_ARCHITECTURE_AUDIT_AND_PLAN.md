# Mark 2.0 — Repository Architecture Audit & Implementation Plan

**Audit Date:** 2026-12-15  
**Target Repository:** `C:\Projects\Mark`  
**Python Runtime:** `.venv` (Python 3.12.10)  

---

## 1. Existing Repository Audit

### 1.1 Confirmed Current Implementation (Verified Directly)
| Subsystem | Observed Implementation | Status |
|---|---|---|
| **Web Server & Entry** | Python `ThreadingHTTPServer` (`ResilientThreadingHTTPServer` + `MarkHandler` in `app.py`, 2742 lines) on `127.0.0.1:8765` (not Flask). Re-exported by `backend/app.py`. | **Working** |
| **Process Supervision** | `launcher.py` + `backend/supervisor.py` on `127.0.0.1:8766` with health checks, stale port cleanup, crash logs, restart rate-limiting (`test_backend_recovery.py`: 8/8 passing). | **Working** |
| **Local LLM & Routing** | Ollama at `127.0.0.1:11434` (`qwen3.5:4b`, `qwen2.5-coder:7b` installed). `backend/providers/llm_clients.py` (`OllamaClient`, `GeminiFlashClient`, `VerifierClient`), `backend/model_router/` (`ModelRouter`, `ModelLifecycleManager`), `backend/providers/cost_guard.py`. | **Working** |
| **Voice I/O** | `voice_service.py` + `tts_engine.py` + `backend/voice/`: Faster-Whisper (`small` on CUDA `float16`), `openWakeWord` (`hey_jarvis`), Whisper `tiny.en` wake spotter, Kokoro-82M ONNX TTS (`bm_lewis`). | **Working** |
| **Frontend UI** | Holo Table V3 in `frontend/index.html`, `frontend/app.js`, `frontend/styles.css`, plus `workspace.js` / `workspace.css` with SSE streaming and upload support. | **Working** |
| **Persistence** | `backend/persistence/database.py` (`MarkDatabase` on `data/mark_state.db`) with SQLite WAL mode and schema migrations V1–V4 (dossiers, plans, tasks, checkpoints, telemetry, provider usage, runtime tasks, workspaces, workflow runs). | **Working** |
| **Memory** | `backend/memory/conversation_manager.py` (token-budgeted rolling summary, in-memory only) and `backend/memory/project_memory.py` (`data/project_checkpoints/active_project.json`). | **Partial** (chat turns not persisted across restarts; no personal memory store) |
| **PDF & Document Engine** | `backend/pdf/` + `backend/document_parser.py`: `pymupdf`, `reportlab`, `pypdf`, `pypdfium2`, `python-pptx`, `xlsxwriter` work. `weasyprint` fails at runtime on Windows due to missing native GTK/Pango DLLs (falls back to ReportLab). | **Partial** (DOCX/XLSX generation & general file ops missing) |
| **Orchestration & Execution** | `backend/orchestrator/orchestrator.py`, `backend/planner/planner.py`, `backend/controller/` (`ExecutionController`, `WorkspaceTools`): tuned for workspace coding and web research (`backend/research_engine/`, `backend/search_providers/`). | **Coding-centric** |
| **Credentials (.env)** | `GROQ_API_KEY` and `GEMINI_API_KEY` are configured; `OPENAI_API_KEY` is not configured. | **Partial** |

### 1.2 Architectural Gaps vs. Mark 2.0 Requirements
1. **No Personal Task & Responsibility Manager (Module B):** Existing `execution_tasks` is only for multi-step coding DAGs, not user commitments, deadlines, priorities, reminders, dependencies, or schedule conflict detection.
2. **In-Memory Conversation History (Module A):** `_conversation_history` and `ConversationHistoryManager` reset on process restart. No persistent fact/preference memory.
3. **No Controlled Operator Tool Registry & Permission Engine (Sections 4–5):** `WorkspaceTools` only operates inside an attached coding `workspace_dir`. No permission scopes, global pause, emergency stop, or general operator tool schemas.
4. **No Windows Desktop Operator (Module C):** `pywinauto`, `pyautogui`, and `uiautomation` are not installed; no app launcher, UIA inspector, window switcher, or screen-state verifier exists.
5. **No Browser Automation (Module D):** `playwright` is not installed; `backend/research_engine/browser.py` is read-only web scraping.
6. **No Multi-AI Collaboration Engine (Module E):** No unified ChatGPT (OpenAI) + Gemini + Ollama orchestration/comparison workflow.
7. **No Personal File & Document Controller (Module F):** `python-docx` and `openpyxl` are missing; no local search, duplicate detection, folder organization, or personal report export.
8. **No Background Scheduler / Startup Recovery / Notifications / Google Workspace (Modules H, I, J):** `apscheduler`, `google-auth`, `google-api-python-client` are missing; no persistent scheduled jobs, daily briefing, Windows toast notifications, or Gmail/Calendar integration.
9. **Heavy Import Side Effects:** Importing `app.py` initializes `VoiceService`, Kokoro-82M, openWakeWord, and Whisper models eagerly. New backend modules must stay decoupled from `app.py` import side effects for fast startup and testability.

---

## 2. Incremental Implementation Plan (Mark 2.0)

### Milestone 1 — Core Operator, Persistent Memory, Permissions & Personal Task Manager (Modules A, B, G-core)
- **Schema V5 (`backend/persistence/database.py`)**: Add tables for `conversation_turns`, `persistent_memories`, `personal_tasks`, `operator_runs`, `operator_step_checkpoints`, `operator_audit_log`, `permission_policies`, `operator_control_state`, `scheduled_jobs`, `notifications`.
- **Persistent Memory (`backend/memory/conversation_manager.py`, `backend/memory/personal_memory.py`)**: Persist/restore conversation turns and extracted user facts/preferences in SQLite across restarts.
- **Permissions & Control (`backend/operator_core/permissions.py`)**: Scope levels (`routine_autonomous`, `sensitive_confirm`, `blocked`), global pause, emergency stop, approval queue, audit trail.
- **Controlled Tool Registry (`backend/operator_core/tool_registry.py`)**: Explicit Pydantic-validated tool schemas, permission checks, execution tracing.
- **Personal Task Manager (`backend/operator_core/task_manager.py`)**: Full CRUD, natural-language task/deadline/priority extraction, dependency/related-task tracking, progress & completion updates, overdue/conflict/forgotten-task detection, study/work schedule recommendations.
- **Operator Execution Engine (`backend/operator_core/engine.py`)**: Natural-language intent classification, multi-step decomposition, sequential checkpointed execution, retry & error recovery, honest verification, non-blocking background job support.
- **Orchestrator & HTTP API (`backend/api/operator_router.py`, `backend/orchestrator/orchestrator.py`, `app.py`)**: Route conversational operator intents cleanly without breaking existing Chat, Voice, PDF, or Workspace flows.

### Milestone 2 — Windows Desktop Operator & File/Document Management (Modules C & F)
- Install `pywinauto`, `pyautogui`, `uiautomation`, `python-docx`, `openpyxl`.
- **`backend/desktop/`**: App launcher (installed apps/PATH/Start Menu), Win32/UIA window management, UIA-first control interaction + PyAutoGUI fallback, session lock/sleep check, screenshot + UI-state verification.
- **`backend/files/`**: Local file search, PDF/DOCX/XLSX/text reading, duplicate detection (SHA-256), smart folder organization (e.g., Downloads), rename/move/mkdir, professional PDF (`reportlab`), DOCX (`python-docx`), and XLSX (`openpyxl`) report generation.

### Milestone 3 — Browser Automation & AI Collaboration (Modules D & E)
- Install `playwright` (and Chromium browser).
- **`backend/browser/`**: Playwright automation controller (persistent profile option, multi-tab management, navigation, form filling, uploads/downloads, data extraction, retries, credential-safe logging).
- **`backend/collaboration/`**: Multi-AI orchestrator coordinating OpenAI (ChatGPT), Google Gemini (`GEMINI_API_KEY`), Groq, and local Ollama (`qwen3.5:4b`), comparing answers, identifying disagreements, and reporting failures honestly when unconfigured/unavailable.

### Milestone 4 — Background Scheduler, Google Workspace, Notifications, Daily Briefing & HUD (Modules H, I, J)
- Install `apscheduler`, `google-auth`, `google-auth-oauthlib`, `google-api-python-client`.
- **`backend/scheduler/`**: Persistent APScheduler + SQLite job store, restart recovery, Windows Task Scheduler registration helper, desktop-session awareness.
- **`backend/integrations/`**: Official OAuth2 Gmail & Google Calendar client (summarize emails, extract deadlines, attachments, draft replies, calendar CRUD & conflict check).
- **`backend/notifications/`**: Windows Toast + in-chat notifications + Daily Briefing synthesizer.
- **`frontend/`**: Add Mark 2.0 Operator/Tasks/Notifications/Pause/Stop HUD controls to Holo Table V3.
