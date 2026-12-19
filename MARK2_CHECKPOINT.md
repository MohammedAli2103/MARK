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

## 4. Real-World Hardware Validation (2026-12-15)
**Target Hardware:** Intel Core i5 13th Gen H-series, NVIDIA RTX 3050 6GB (`6144 MiB`), `16013.2 MB` RAM, Windows + Ollama (`qwen3.5:4b`).
- **Baseline Pre-Mark System RAM**: `10,783.9 MB` used / `5,229.3 MB` free (`67.0%`); GPU VRAM `0 MB` used (`6,001 MB` free); Ollama idle RSS `47.6 MB`.
- **Clean Start Settled (`app.py` 21.7s)**: System RAM `12,611.9 MB` used / `3,401.3 MB` free (`78.0%`); `app.py` RSS `828.9 MB`; `supervisor.py` RSS `28.6 MB`; GPU VRAM `3,441 MB` (`qwen3.5:4b` `2,929.0 MB` 100% on GPU, `2048` ctx, `keep_alive=3m`). Whisper STT lazy-unloaded (`whisper_stt_loaded: false`).
- **Peak Observed Consumption**: Chat peak system RAM `14,398.6 MB` (`1,614.5 MB` free); Chat + concurrent Whisper `small` + Kokoro TTS overall peak `15,095.5 MB` RAM and `4,696 MB / 6,144 MB` GPU VRAM (`1,306 MB` free). `app.py` RSS across 7 consecutive requests remained steady (`831.2 MB` -> `836.9 MB`), with `in_memory_history_items` capped at `60` (`30` after reclaim).
- **Ollama Cold Load & Chat Latency**: Direct cold load `qwen3.5:4b` (`num_ctx=4096`): `3.692s`; 5 LLM chat/weather turns avg `18.096s` (`10.617s`–`24.827s`), deterministic task operator `0.071s`, natural-language memory check `0.823s`; overall 7-request average `13.053s`.
- **Voice Latency**: Kokoro TTS (`/api/tts`) `1.467s`; Faster-Whisper `small` cold lazy-load STT `2.890s`, warm STT `0.305s`, post-reclaim reload STT `1.599s`; Whisper `tiny.en` CPU wake detection `339.5ms`.
- **Unload & Memory Reclamation**: `POST /api/models/unload` evicted `qwen3.5:4b` in `0.330s`; `POST /api/system/memory/free` freed `258.8 MB` RAM (`3,848.0 MB` -> `4,106.8 MB` free), unloaded Whisper `small`, trimmed history buffers, and dropped GPU VRAM from `4,696 MB` to `91 MB` (`4,605 MB` VRAM freed). Concurrent unload while a lease is active safely raised `MODEL_IN_USE`.
- **Parity & Fixes Applied During Validation**: Fixed `VRAMObservation` key lookup in `backend/stability/runtime_manager.py` (now exact 1:1 match with `nvidia-smi` `6144/739/5263 MB` and Win32 `GlobalMemoryStatusEx`), tightened `system_memory_status` regex in `backend/operator_core/engine.py`, and bounded startup `_conversation_history` load (`[-60:]`) in `app.py`. Post-fix verification (`tests/test_mark2_memory_management.py`, `test_mark2_milestone1..4`, `test_mark2_http_api`): `25/25 passed`.
- **Remaining Issues**: Pre-existing `test_wake_optimization.py::test_03_openwakeword_jarvis_latency_and_score` failed on zero-padded Kokoro audio (`0.87s` truncated buffer); addressed in final pass below.

## 5. Final Reliability & Resource Optimization (2026-12-15)
- **Intelligent Weather Routing (`backend/specialized/weather.py`, `backend/orchestrator/orchestrator.py`, `backend/research_engine/agent.py`, `app.py`)**:
  - Added `is_weather_query()` and expanded `clean_location_input()` for today's weather, current temperature, rain probability, forecasts, and current conditions without requiring `always_search=True`.
  - Moved weather check ahead of `TECHNICAL_EXPLANATION` (`what is...`) in `MarkOrchestrator.classify_and_route` and prevented conceptual non-weather prompts (e.g. sales forecast scripts, DHT22 sensors) from being misrouted as weather.
  - Enforced explicit separation between **Current Observed Conditions** and **Forecast Projections**, and honest error reporting when Open-Meteo retrieval fails instead of fabricated values.
  - Live `/api/chat` verification (`always_search=False`): Mysuru (`29.8°C`, `0%` rain, `30.173s`), London rain probability (`13.7°C`, `14%` rain, `23.761s`), Tokyo forecast (`6.1°C`, `98%` rain, `29.148s`); non-weather `"What is the capital of France in one sentence?"` preserved direct routing (`17.505s`).
- **Whisper Automatic Idle Unloading (`backend/voice/whisper_manager.py`, `app.py`, `backend/voice/audio_pipeline.py`, `frontend/js/history_settings.js`)**:
  - Implemented `WhisperLifecycleManager` with configurable `MARK_WHISPER_IDLE_TIMEOUT` (default `120.0s`), active-transcription locking (refuses concurrent unload with `skipped_reason="active_transcription"`), timer reset on every transcription/LID call, and continuous-session protection (`voice_service.session_active`).
  - Live hardware timing (`MARK_WHISPER_IDLE_TIMEOUT=5s`): cold STT `3.048s` (`vram_used_mb: 731`, `mark_rss_mb: 1536.7 MB`), warm STT `0.310s`; after 5s idle unload GPU VRAM dropped **`731 MB` → `91 MB`** (`640 MB` VRAM freed, `status: unloaded`, `last_unload_reason: idle_timeout`), while CUDA host runtime RSS in Windows stayed `1529.5 MB` (vs `833.8 MB` before first CUDA STT load); next voice request transparently reloaded Whisper in `1.801s`.
- **OpenWakeWord Test Root-Cause Fix (`test_wake_optimization.py`)**:
  - Root cause: Kokoro `"Hey Jarvis"` (`0.87s`) ended immediately after the last phoneme, before `openWakeWord` ONNX's sliding acoustic lookahead window aligned (`0.0622` score). Appending `1.0s` of continuous-stream trailing silence (matching live microphone input) keeps `score >= 0.45` and `< 25ms` assertions unchanged (`0.9984` max score, `1.48ms` avg inference latency).
- **Final Regression Suites**:
  - `tests/test_mark2_reliability_and_whisper_lifecycle.py` (6/6), `test_wake_optimization.py` (7/7), `tests/test_mark2_memory_management.py` (7/7), `tests/test_orchestrator_and_cost_guard.py` (4/4), `tests/test_voice_intelligence_upgrade.py`, `tests/test_full_duplex_voice_and_search.py`: **52/52 passed**.
  - `tests/test_mark2_milestone1..4` + `tests/test_mark2_http_api.py` + `tests/test_mark2_ui_playwright.py`: **19/19 passed**.
  - `test_pdf_creation.py`: **42/45 passed**; 3 pre-existing unrelated failures (`test_30` intent regex for `"Compile a cheat sheet"`, `test_43` & `test_45` C-snippet `gcc` validation in `backend/pdf/quality_inspector.py`).
