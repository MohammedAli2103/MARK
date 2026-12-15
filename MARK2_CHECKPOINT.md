# Mark 2.0 — Persistent Project Checkpoint

**Updated:** 2026-12-15  
**Branch:** `feature/mark-2-ui-redesign`  
**Status:** Complete Mark 2.0 Backend & 11-Screen Interactive Website UI Implemented and Verified

---

## 1. Current Architecture
- **Entrypoint & HTTP Server**: `app.py` (`ThreadingHTTPServer` / `MarkHandler` on `127.0.0.1:8765`, supervised by `backend/supervisor.py` on `127.0.0.1:8766`, launched via `launcher.py`).
- **Modular Operator & UI APIs**: `backend/api/operator_router.py` + `backend/api/ui_endpoints.py` wired into `MarkHandler` (`GET`, `POST`, `PUT`, `DELETE`), `/api/chat`, and `voice_chat_handler`.
- **SQLite Persistence**: `backend/persistence/database.py` (`data/mark_state.db`) at **Schema V6** (`conversation_turns`, `persistent_memories`, `personal_tasks`, `operator_runs`, `operator_step_checkpoints`, `operator_audit_log`, `permission_policies`, `operator_control_state`, `operator_approvals`, `scheduled_jobs`, `notifications`, `calendar_events`, `user_settings`).
- **Mark 2.0 Frontend (`frontend/`)**:
  - `frontend/index.html` & `frontend/styles.css`: Dark operator shell (`#0C0E14`, `#10131C`, `#141722`, `#1A1E2B`, `#292E40`, `#9478FF`, `#65A8FF`), collapsible sidebar with tooltips & persistent state, top bar with search (`Ctrl+K`), notification/approval popover, E-STOP button, connection pill, and profile chip.
  - `frontend/js/icons.js`: Offline-safe Lucide SVG icon registry.
  - `frontend/js/api.js`: Centralized API client & toast notifications.
  - `frontend/js/voice.js`: Preserved Whisper STT (`/api/transcribe`), Kokoro TTS (`/api/tts` + Web Audio pipeline), Hands-Free toggle, Headphones mode, Barge-In, and file upload (`/api/upload`).
  - `frontend/js/shell.js`: 11-page router (`#dashboard`, `#chat`, `#tasks`, `#calendar`, `#automations`, `#desktop`, `#browser`, `#files`, `#models`, `#history`, `#settings`), global status polling, Task/Event/Schedule modals.
  - `frontend/js/dashboard.js`: Greeting, live clock, 4 real KPI stats, Quick Actions, Today's Priorities, Daily Briefing, and Recent Verified Activity.
  - `frontend/js/chat.js`: Streaming AI Chat, history persistence, attachments, voice input/output, stop/retry, model selector (`auto`, local Ollama, `gemini`, `chatgpt`, `collaborate`), and Live Execution step timeline.
  - `frontend/js/tasks.js`, `frontend/js/calendar.js`, `frontend/js/automations.js`: Persistent task manager (List & Deadline Calendar views, dependencies, reminders, conflicts), Calendar (Month/Week/Day views, local events + task deadlines + Google Calendar status), and Automation Center (Pause/Resume/Stop/Retry/Schedule).
  - `frontend/js/desktop_browser.js`, `frontend/js/files_models.js`, `frontend/js/history_settings.js`, `frontend/js/palette.js`: Desktop Control (session check, live screenshot preview, open windows, shortcuts), Browser Operator (Playwright status, tabs, navigate/extract), Files & Documents (search, preview, download, organize, duplicates, PDF/DOCX/XLSX generation), AI Models (Ollama + verified ChatGPT/Gemini/Groq status & live test), Activity History filters, Settings (all sections + permissions + memory), and `Ctrl+K` Global Command Palette.

## 2. Verified Test Suites
- `tests/test_mark2_milestone1.py`: 6/6 passed.
- `tests/test_mark2_milestone2.py`: 4/4 passed.
- `tests/test_mark2_milestone3.py`: 2/2 passed.
- `tests/test_mark2_milestone4_and_acceptance.py`: 4/4 passed.
- `tests/test_mark2_http_api.py`: 2/2 passed.
- `tests/test_mark2_ui_playwright.py`: 1/1 passed (real Chrome across all 11 screens, `Ctrl+K`, sidebar collapse, task creation, AI Chat streaming + live execution, mobile viewport, 0 page/console errors).
- `tests/test_backend_recovery.py`: 8/8 passed.
- `tests/test_mark2_memory_management.py`: 7/7 passed (normal, warning lightweight mode, critical non-contradictory guard, live VRAM/bounded keep_alive, bounded chat history, model unload recovery, HTTP diagnostics & reclaim).

## 3. Memory Management & Optimization Architecture
- **Consistent Warning vs Critical Guard (`backend/stability/runtime_manager.py`)**: Separated Warning (`< 1024 MB` free or `>= 90%` used -> activates lightweight mode, reduced context, bounded keep-alive) from Critical (`< 350 MB` free or `>= 98%` used -> attempts `reclaim_memory()`, then pauses heavy workflows while preserving lightweight operator/status commands). Reason strings state the exact triggered condition without contradiction.
- **Live GPU VRAM Probe (`backend/performance/monitor.py`, `backend/model_router/router.py`)**: Replaced hardcoded static VRAM values with a 5s TTL `nvidia-smi` sampler and fixed `snap.vram_free_mb`.
- **Context & Startup RAM Conservation (`app.py`, `voice_service.py`, `backend/mroce/budgeter.py`)**: Replaced `keep_alive: -1` with bounded `MARK_OLLAMA_KEEP_ALIVE` (default `3m`), lazy-loaded main Whisper STT (`MARK_PREWARM_WHISPER=0`), moved `tiny.en` wake spotting to CPU `int8` by default (`MARK_WAKE_DEVICE=cpu`) to keep 6 GB GPU VRAM free for Ollama KV cache, capped `_conversation_history` in RAM at 60 items, and dynamically scaled `num_ctx` down (`2048`/`4096`) under memory pressure.
- **Diagnostics & Reclaim UI/APIs (`backend/api/ui_endpoints.py`, `frontend/js/history_settings.js`, `frontend/js/files_models.js`)**: Added `GET /api/system/memory`, `POST /api/system/memory/free`, `POST /api/models/unload`, Settings **Memory & Resource Diagnostics** card, and AI Models live VRAM/Ollama RAM status + **Unload Model** button.
