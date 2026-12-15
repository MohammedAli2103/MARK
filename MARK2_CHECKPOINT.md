# Mark 2.0 — Persistent Project Checkpoint

**Updated:** 2026-12-15  
**Status:** Core Mark 2.0 Operator Architecture & All Modules A–J Implemented and Verified via Unit/Integration Tests

---

## 1. Current Architecture
- **Entrypoint & HTTP Server**: `app.py` (`ThreadingHTTPServer` / `MarkHandler` on `127.0.0.1:8765`, supervised by `backend/supervisor.py` on `127.0.0.1:8766`, launched via `launcher.py`).
- **Modular Operator API**: `backend/api/operator_router.py` wired into `MarkHandler` (`GET`, `POST`, `PUT`, `DELETE`) and `/api/chat` + `voice_chat_handler`.
- **SQLite Persistence**: `backend/persistence/database.py` (`data/mark_state.db`) upgraded to **Schema V5** adding `conversation_turns`, `persistent_memories`, `personal_tasks`, `operator_runs`, `operator_step_checkpoints`, `operator_audit_log`, `permission_policies`, `operator_control_state`, `operator_approvals`, `scheduled_jobs`, and `notifications`.
- **Frontend**: Holo Table V3 (`frontend/index.html`, `frontend/app.js`, `frontend/styles.css`, `frontend/operator.js`) with persisted `/api/history` restore on startup, Operator Hub drawer (Tasks & Deadlines, Daily Briefing, Alerts & Approvals, Control & Audit), and header `E-STOP` button.

## 2. Implemented Modules
| Module | Files | Capabilities |
|---|---|---|
| **A. Conversational Operator & Persistent Memory** | `backend/memory/conversation_manager.py`, `backend/memory/personal_memory.py`, `backend/operator/engine.py` | Persistent conversation turns across restarts, long-term personal memory extraction & search, natural-language intent classification, ambiguity clarification. |
| **B. Personal Task & Responsibility Manager** | `backend/operator/task_manager.py` | Persistent task DB, deadline parsing (`Friday`, `tomorrow`, `in N days`), priorities, dependencies, related tasks, progress, overdue/conflict/forgotten-work detection, schedule recommendations. |
| **C. Windows Desktop Operator** | `backend/desktop/operator.py`, `backend/desktop/tools.py` | Interactive desktop session check, app resolution & verified launch (`open_app`, `open_chrome_tabs`, `open_folder`), Win32 window management, UI Automation inspection/click + PyAutoGUI fallback, screenshots. |
| **D. Browser Automation** | `backend/browser/controller.py`, `backend/browser/tools.py` | Dedicated-thread Playwright actor using Chrome/Edge/Chromium, persistent profile (`data/browser_profile`), multi-tab, extract, form fill, upload, download verification, multi-step workflow + failure reporting. |
| **E. AI Collaboration** | `backend/collaboration/ai_collaborator.py`, `backend/collaboration/tools.py` | Concurrent consultation of ChatGPT (OpenAI), Gemini, Groq, and local Ollama (`qwen3.5:4b`), honest unavailable reporting when keys are missing/failing, agreement/disagreement synthesis. |
| **F. File & Document Management** | `backend/files/manager.py`, `backend/files/doc_generator.py`, `backend/files/tools.py` | Local search, PDF/DOCX/XLSX/text reading, folder organization with verification, SHA-256 duplicate scan, move/rename/mkdir, ReportLab PDF, `python-docx` DOCX, and `openpyxl` XLSX report generation. |
| **G. Automated Task Finisher & Safety** | `backend/operator/engine.py`, `backend/operator/tool_registry.py`, `backend/operator/permissions.py` | Pydantic-validated tool registry, scoped permissions (`autonomous`, `confirm`, `blocked`), global pause, emergency stop, secret-redacted audit log, step checkpointing, retries, background workers, startup recovery. |
| **H. Background Scheduler** | `backend/scheduler/worker.py`, `backend/scheduler/tools.py` | APScheduler + SQLite job persistence surviving restarts, deadline reminder monitor, session-lock deferral for desktop GUI jobs, Windows Startup `.bat` registration helper. |
| **I. Email & Calendar Intelligence** | `backend/integrations/google_workspace.py`, `backend/integrations/tools.py` | Official OAuth2 Gmail & Google Calendar client (summarize emails, extract deadlines/attachments, draft replies, guarded `email.send`, calendar events & conflict detection). |
| **J. Notifications & Daily Briefing** | `backend/notifications/manager.py`, `backend/notifications/briefing.py`, `backend/notifications/tools.py` | Persistent in-chat notification feed, Windows Toast notifications via PowerShell WinRT, 7-section Daily Briefing generator. |

## 3. Verified Test Results
- `tests/test_mark2_milestone1.py`: 6/6 passed.
- `tests/test_mark2_milestone2.py`: 4/4 passed.
- `tests/test_mark2_milestone3.py`: 2/2 passed (real Chrome Playwright portal + honest AI collaboration).
- `tests/test_mark2_milestone4_and_acceptance.py`: 4/4 passed.
- `tests/test_mark2_http_api.py`: 2/2 passed.
- `tests/test_backend_recovery.py`: 8/8 passed (existing recovery suite preserved).

## 4. External Credentials & Configuration Notes
- **`GEMINI_API_KEY`** and **`GROQ_API_KEY`**: Already present in `.env`.
- **`OPENAI_API_KEY`** (optional, for ChatGPT collaboration): Not set in `.env`; add `OPENAI_API_KEY=...` and optional `OPENAI_MODEL=gpt-4o-mini` in `.env`.
- **Google Workspace (Gmail & Calendar)**: Place OAuth2 Desktop client credentials at `config/google_credentials.json` and run interactive `google.authorize` once to create `data/google_token.json`.

## 5. Next Steps for Live End-to-End Use
1. Start Mark via `C:\Projects\Mark\.venv\Scripts\python.exe launcher.py` (or `app.py`) and open `http://127.0.0.1:8765`.
2. Optionally configure `OPENAI_API_KEY` in `.env` and `config/google_credentials.json` for ChatGPT and Gmail/Calendar.
3. Run live conversational acceptance checks in the Holo Table V3 UI (`OPERATOR` drawer, `BRIEFING`, `E-STOP`, and chat prompts).
