"""
Modular Mark 2.0 UI Backend Endpoints for:
- Calendar (local SQLite events + task deadlines + Google Calendar sync)
- Desktop Control (session status, active window, shortcuts, live screenshots)
- Browser Operator (Playwright status, active tabs, close, recent audit)
- Files & Documents (browse, preview, download, organize, duplicates, reports)
- AI Models (Ollama models, active model, ChatGPT/Gemini/Groq status & live test)
- Activity History (filterable timeline)
- Settings (persistent user settings + permissions + voice/performance sync)
"""

from datetime import datetime
import json
import logging
import mimetypes
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import uuid

from backend.desktop.operator import KNOWN_FOLDERS, SCREENSHOT_DIR, desktop_operator
from backend.files.doc_generator import DEFAULT_REPORTS_DIR, document_generator
from backend.files.manager import file_manager
from backend.operator_core.engine import operator_engine
from backend.operator_core.permissions import permission_manager
from backend.operator_core.task_manager import personal_task_manager
from backend.persistence.database import mark_db

logger = logging.getLogger("Mark.API.UIEndpoints")

DEFAULT_SETTINGS: Dict[str, Dict[str, Any]] = {
    "general": {"user_name": "Mark User", "assistant_name": "Mark 2.0", "timezone": "local", "startup_enabled": False},
    "appearance": {"theme": "midnight", "sidebar_collapsed": False, "compact_cards": False},
    "ai_models": {"default_chat_model": "auto", "local_model": os.environ.get("MODEL", "qwen3.5:4b"), "performance_mode": "BALANCED"},
    "voice": {"hands_free": True, "headphones_mode": False, "auto_speak_replies": True, "whisper_model": "small", "kokoro_voice": "bm_lewis"},
    "memory": {"auto_extract_memories": True, "persist_conversation": True},
    "notifications": {"desktop_toasts": True, "deadline_alerts": True, "daily_briefing_hour": 8},
    "browser": {"headless": False, "use_persistent_profile": True},
    "desktop": {"prefer_uia": True, "verify_launches": True},
}


def _safe_allowed_roots() -> List[Path]:
    roots = [
        DEFAULT_REPORTS_DIR.resolve(),
        (Path(__file__).resolve().parent.parent.parent / "data" / "artifacts").resolve(),
        SCREENSHOT_DIR.resolve(),
    ]
    for k in ("downloads", "documents", "desktop"):
        p = KNOWN_FOLDERS.get(k)
        if p and p.exists():
            roots.append(p.resolve())
    return roots


def _is_path_allowed(target: Path) -> bool:
    try:
        res = target.resolve()
    except Exception:
        return False
    for root in _safe_allowed_roots():
        try:
            res.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def handle_ui_endpoints(handler: Any, path: str, method: str, query: Dict[str, List[str]], read_json_fn: Any) -> bool:
    # ==================== CALENDAR ====================
    if path == "/api/calendar/events" and method == "GET":
        days_ahead = int(query.get("days_ahead", ["60"])[0])
        with mark_db.connection() as conn:
            rows = conn.execute("SELECT * FROM calendar_events ORDER BY start_iso ASC").fetchall()
        local_events = [dict(r) for r in rows]

        tasks = personal_task_manager.list_tasks(include_completed=True)
        task_events = [
            {
                "event_id": f"task_{t.task_id}",
                "task_id": t.task_id,
                "title": t.title,
                "description": t.description,
                "start_iso": t.deadline_iso,
                "end_iso": t.deadline_iso,
                "priority": t.priority,
                "status": t.status,
                "source": "task_deadline",
            }
            for t in tasks
            if t.deadline_iso
        ]

        google_events: List[Dict[str, Any]] = []
        google_configured = False
        google_error = ""
        try:
            from backend.integrations.google_workspace import google_workspace_client
            google_configured = google_workspace_client.is_configured()
            if google_configured:
                g_res = google_workspace_client.list_calendar_events(days_ahead=days_ahead)
                if g_res.get("success"):
                    for ev in g_res.get("events", []):
                        google_events.append({
                            "event_id": f"gcal_{ev.get('id', '')}",
                            "title": ev.get("summary", "(Untitled)"),
                            "start_iso": ev.get("start", ""),
                            "end_iso": ev.get("end", ""),
                            "location": ev.get("location", ""),
                            "source": "google_calendar",
                        })
                else:
                    google_error = g_res.get("error", "")
            else:
                google_error = "Google Calendar not connected (place config/google_credentials.json to sync)."
        except Exception as exc:
            google_error = str(exc)

        handler.respond(200, {
            "local_events": local_events,
            "task_deadlines": task_events,
            "google_events": google_events,
            "google_configured": google_configured,
            "google_error": google_error,
        })
        return True

    if path == "/api/calendar/events" and method == "POST":
        body = read_json_fn(handler)
        if body is None:
            return True
        title = str(body.get("title", "")).strip()
        start_iso = str(body.get("start_iso", "")).strip()
        if not title or not start_iso:
            handler.respond(400, {"error": "title and start_iso are required"})
            return True
        eid = f"cal_{uuid.uuid4().hex[:10]}"
        now = time.time()
        with mark_db.connection() as conn:
            conn.execute(
                """
                INSERT INTO calendar_events
                (event_id, title, description, start_iso, end_iso, all_day, location, category, reminder_minutes, source, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'local', ?, ?)
                """,
                (
                    eid,
                    title[:180],
                    str(body.get("description", ""))[:1000],
                    start_iso,
                    str(body.get("end_iso", start_iso)),
                    1 if body.get("all_day") else 0,
                    str(body.get("location", ""))[:200],
                    str(body.get("category", "event"))[:40],
                    int(body.get("reminder_minutes", 30)),
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM calendar_events WHERE event_id = ?", (eid,)).fetchone()
        handler.respond(201, {"event": dict(row)})
        return True

    if path.startswith("/api/calendar/events/") and method == "PUT":
        eid = path[len("/api/calendar/events/"):].strip("/")
        body = read_json_fn(handler)
        if body is None:
            return True
        with mark_db.connection() as conn:
            existing = conn.execute("SELECT * FROM calendar_events WHERE event_id = ?", (eid,)).fetchone()
            if not existing:
                handler.respond(404, {"error": "Event not found"})
                return True
            cur_d = dict(existing)
            conn.execute(
                """
                UPDATE calendar_events
                SET title = ?, description = ?, start_iso = ?, end_iso = ?, location = ?, category = ?, updated_at = ?
                WHERE event_id = ?
                """,
                (
                    str(body.get("title", cur_d["title"])),
                    str(body.get("description", cur_d["description"])),
                    str(body.get("start_iso", cur_d["start_iso"])),
                    str(body.get("end_iso", cur_d["end_iso"])),
                    str(body.get("location", cur_d["location"])),
                    str(body.get("category", cur_d["category"])),
                    time.time(),
                    eid,
                ),
            )
            row = conn.execute("SELECT * FROM calendar_events WHERE event_id = ?", (eid,)).fetchone()
        handler.respond(200, {"event": dict(row)})
        return True

    if path.startswith("/api/calendar/events/") and method == "DELETE":
        eid = path[len("/api/calendar/events/"):].strip("/")
        with mark_db.connection() as conn:
            cur = conn.execute("DELETE FROM calendar_events WHERE event_id = ?", (eid,))
        handler.respond(200 if cur.rowcount > 0 else 404, {"deleted": cur.rowcount > 0, "event_id": eid})
        return True

    # ==================== AUTOMATION RETRY / RUN NOW ====================
    if path.startswith("/api/operator/runs/") and path.endswith("/retry") and method == "POST":
        rid = path[len("/api/operator/runs/"):-len("/retry")].strip("/")
        run = operator_engine.get_run(rid)
        if not run:
            handler.respond(404, {"error": "Run not found"})
            return True
        from backend.operator_core.engine import OperatorStep
        steps = [OperatorStep(step_index=s["step_index"], tool_name=s["tool_name"], args=s.get("args", {}), description=s.get("description", "")) for s in run.get("steps", [])]
        res = operator_engine.execute_steps(run["user_request"], steps, intent=run["intent"])
        handler.respond(200, res)
        return True

    if path.startswith("/api/scheduler/jobs/") and path.endswith("/run") and method == "POST":
        jid = path[len("/api/scheduler/jobs/"):-len("/run")].strip("/")
        from backend.scheduler.worker import background_scheduler
        res = background_scheduler.execute_job_now(jid)
        handler.respond(200 if res.get("success") else 400, res)
        return True

    # ==================== DESKTOP CONTROL ====================
    if path == "/api/desktop/status" and method == "GET":
        active, session_msg = desktop_operator.is_session_active()
        wins = desktop_operator.list_windows() if active else []
        scr = desktop_operator.inspect_screen(max_elements=20) if active else {"foreground_window": "", "ui_elements": []}
        audit = [a for a in permission_manager.get_audit_log(limit=60) if str(a.get("tool_name", "")).startswith("desktop.")][:15]
        shortcuts = []
        for label, app_key in [("Google Chrome", "chrome"), ("VS Code", "vscode"), ("Microsoft Edge", "edge"), ("File Explorer", "explorer"), ("Notepad", "notepad"), ("Calculator", "calculator"), ("Windows Settings", "ms-settings:")]:
            exe = desktop_operator.resolve_executable(app_key)
            shortcuts.append({"label": label, "app_name": app_key, "available": bool(exe), "path": exe or ""})
        SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
        shots = sorted(SCREENSHOT_DIR.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True)[:5]
        handler.respond(200, {
            "connected": active,
            "session_message": session_msg,
            "foreground_window": scr.get("foreground_window", ""),
            "ui_elements": scr.get("ui_elements", []),
            "open_windows": [w.to_dict() for w in wins[:25]],
            "shortcuts": shortcuts,
            "recent_history": audit,
            "latest_screenshot": f"/api/desktop/screenshot/{shots[0].name}" if shots else "",
        })
        return True

    if path == "/api/desktop/screenshot" and method == "POST":
        res = desktop_operator.capture_screenshot()
        if res.get("success") and res.get("output_path"):
            fname = Path(res["output_path"]).name
            res["url"] = f"/api/desktop/screenshot/{fname}"
        handler.respond(200 if res.get("success") else 400, res)
        return True

    if path.startswith("/api/desktop/screenshot/") and method == "GET":
        fname = Path(path[len("/api/desktop/screenshot/"):].strip("/")).name
        fpath = (SCREENSHOT_DIR / fname).resolve()
        if not fpath.is_file() or fpath.parent != SCREENSHOT_DIR.resolve():
            handler.respond(404, {"error": "Screenshot not found"})
            return True
        handler.respond(200, fpath.read_bytes(), content_type="image/png")
        return True

    # ==================== BROWSER OPERATOR ====================
    if path == "/api/browser/status" and method == "GET":
        from backend.browser.controller import browser_controller, sync_playwright
        pw_installed = sync_playwright is not None
        active_session = browser_controller._context is not None
        tabs = []
        current_url = ""
        if active_session:
            try:
                tab_res = browser_controller.list_tabs()
                tabs = tab_res.get("tabs", [])
                act = [t for t in tabs if t.get("active")]
                current_url = act[0]["url"] if act else (tabs[0]["url"] if tabs else "")
            except Exception:
                active_session = False
        audit = [a for a in permission_manager.get_audit_log(limit=80) if str(a.get("tool_name", "")).startswith("browser.")][:25]
        handler.respond(200, {
            "playwright_installed": pw_installed,
            "connected": active_session,
            "status_label": "ACTIVE SESSION" if active_session else ("READY (IDLE)" if pw_installed else "PLAYWRIGHT MISSING"),
            "tabs": tabs,
            "current_url": current_url,
            "profile_dir": str(browser_controller.profile_dir),
            "history": audit,
        })
        return True

    if path == "/api/browser/close" and method == "POST":
        from backend.browser.controller import browser_controller
        res = browser_controller.close()
        handler.respond(200, res)
        return True

    # ==================== FILES & DOCUMENTS ====================
    if path == "/api/files/list" and method == "GET":
        folder = query.get("folder", ["all"])[0].lower()
        q_str = query.get("q", [""])[0]
        ext = query.get("ext", [""])[0]
        target_dir = None
        if folder == "reports":
            DEFAULT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            target_dir = str(DEFAULT_REPORTS_DIR)
        elif folder in ("downloads", "documents", "desktop"):
            target_dir = folder
        res = file_manager.search_files(query=q_str, directory=target_dir, extension=ext, sort_by="mtime", limit=60)
        generated_pdfs = []
        try:
            from backend.pdf.tools import list_pdfs
            generated_pdfs = list_pdfs()
        except Exception:
            pass
        report_files = []
        if DEFAULT_REPORTS_DIR.is_dir():
            for p in sorted(DEFAULT_REPORTS_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
                if p.is_file():
                    st = p.stat()
                    report_files.append({
                        "name": p.name,
                        "path": str(p),
                        "size_bytes": st.st_size,
                        "modified": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
                        "extension": p.suffix.lower(),
                    })
        handler.respond(200, {
            "files": res.get("files", []),
            "reports": report_files[:30],
            "generated_pdfs": generated_pdfs[:30],
            "folder": folder,
        })
        return True

    if path == "/api/files/preview" and method == "GET":
        fpath_raw = query.get("path", [""])[0]
        if not fpath_raw:
            handler.respond(400, {"error": "path is required"})
            return True
        target = Path(fpath_raw).resolve()
        if not _is_path_allowed(target):
            handler.respond(403, {"error": "Path is outside permitted user document directories"})
            return True
        res = file_manager.read_document(str(target), max_chars=15000)
        handler.respond(200 if res.get("success") else 404, res)
        return True

    if path == "/api/files/download" and method == "GET":
        fpath_raw = query.get("path", [""])[0]
        target = Path(fpath_raw).resolve()
        if not _is_path_allowed(target) or not target.is_file():
            handler.respond(404, {"error": "File not found or not permitted"})
            return True
        ctype, _ = mimetypes.guess_type(str(target))
        data = target.read_bytes()
        handler.send_response(200)
        handler.send_header("Content-Type", ctype or "application/octet-stream")
        handler.send_header("Content-Disposition", f'attachment; filename="{target.name}"')
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)
        return True

    if path == "/api/files/organize" and method == "POST":
        body = read_json_fn(handler) or {}
        folder = str(body.get("folder", "downloads"))
        dry_run = bool(body.get("dry_run", False))
        res = file_manager.organize_folder(folder, dry_run=dry_run)
        handler.respond(200 if res.get("success") else 400, res)
        return True

    if path == "/api/files/duplicates" and method == "POST":
        body = read_json_fn(handler) or {}
        folder = str(body.get("folder", "downloads"))
        res = file_manager.find_duplicates(folder)
        handler.respond(200 if res.get("success") else 400, res)
        return True

    if path == "/api/files/generate-report" and method == "POST":
        body = read_json_fn(handler) or {}
        fmt = str(body.get("format", "pdf")).lower()
        title = str(body.get("title", "Mark 2.0 — Pending Responsibilities & Deadlines Report"))
        if fmt == "docx":
            res = document_generator.generate_docx_report(title=title, include_tasks=True)
        elif fmt == "xlsx":
            res = document_generator.generate_xlsx_report(title=title, include_tasks=True)
        else:
            res = document_generator.generate_pdf_report(title=title, include_tasks=True)
        handler.respond(200 if res.get("success") else 400, res)
        return True

    # ==================== AI MODELS ====================
    if path == "/api/models/status" and method == "GET":
        from backend.providers.llm_clients import ollama_client
        from backend.model_router import model_router
        installed = ollama_client.list_installed_models(force_refresh=True)
        ollama_running = len(installed) > 0
        if not ollama_running:
            # Probe /api/tags directly in case zero models installed but daemon alive
            try:
                from urllib.request import urlopen
                with urlopen(f"{ollama_client.base_url}/api/tags", timeout=1.2) as r:
                    ollama_running = (r.status == 200)
            except Exception:
                ollama_running = False

        openai_cfg = bool(os.environ.get("OPENAI_API_KEY", "").strip())
        gemini_cfg = bool(os.environ.get("GEMINI_API_KEY", "").strip())
        groq_cfg = bool(os.environ.get("GROQ_API_KEY", "").strip())
        handler.respond(200, {
            "ollama": {
                "connected": ollama_running,
                "url": ollama_client.base_url,
                "models": installed,
                "active_model": os.environ.get("MODEL", model_router.get_active_model()),
                "performance_mode": model_router.current_mode,
            },
            "providers": {
                "chatgpt": {
                    "configured": openai_cfg,
                    "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                    "status": "CONFIGURED" if openai_cfg else "NOT CONFIGURED",
                },
                "gemini": {
                    "configured": gemini_cfg,
                    "model": os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
                    "status": "CONFIGURED" if gemini_cfg else "NOT CONFIGURED",
                },
                "groq": {
                    "configured": groq_cfg,
                    "model": os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
                    "status": "CONFIGURED" if groq_cfg else "NOT CONFIGURED",
                },
            },
        })
        return True

    # ==================== MEMORY DIAGNOSTICS & CLEANUP ====================
    if path == "/api/system/memory" and method == "GET":
        from backend.stability.runtime_manager import resource_monitor
        handler.respond(200, resource_monitor.get_detailed_diagnostics())
        return True

    if path == "/api/system/memory/free" and method == "POST":
        body = read_json_fn(handler) or {}
        aggressive = bool(body.get("aggressive", True))
        unload_ollama = bool(body.get("unload_ollama", True))
        from backend.stability.runtime_manager import resource_monitor
        res = resource_monitor.reclaim_memory(aggressive=aggressive, unload_ollama=unload_ollama)
        res["diagnostics"] = resource_monitor.get_detailed_diagnostics()
        handler.respond(200, res)
        return True

    if path == "/api/models/unload" and method == "POST":
        body = read_json_fn(handler) or {}
        model_name = str(body.get("model") or os.environ.get("MODEL", "qwen3.5:4b")).strip()
        from backend.model_router.lifecycle import model_lifecycle_manager
        from backend.stability.runtime_manager import resource_monitor
        ok, dur, msg = model_lifecycle_manager.unload_model(model_name)
        handler.respond(200 if ok else 409, {
            "unloaded": ok,
            "model": model_name,
            "duration_sec": round(dur, 3),
            "message": msg,
            "diagnostics": resource_monitor.get_detailed_diagnostics(),
        })
        return True

    if path == "/api/models/select" and method == "POST":
        body = read_json_fn(handler) or {}
        from backend.model_router import model_router
        if body.get("local_model"):
            os.environ["MODEL"] = str(body["local_model"]).strip()
        if body.get("performance_mode"):
            model_router.set_performance_mode(str(body["performance_mode"]))
        handler.respond(200, {
            "active_model": os.environ.get("MODEL", model_router.get_active_model()),
            "performance_mode": model_router.current_mode,
        })
        return True

    if path == "/api/models/test" and method == "POST":
        body = read_json_fn(handler) or {}
        prov = str(body.get("provider", "ollama")).lower().strip()
        from backend.collaboration.ai_collaborator import ai_collaborator
        if prov == "ollama":
            r = ai_collaborator._query_ollama("Reply with exactly: OK", timeout=15.0)
        elif prov == "gemini":
            r = ai_collaborator._query_gemini("Reply with exactly: OK", timeout=15.0)
        elif prov == "chatgpt":
            r = ai_collaborator._query_chatgpt("Reply with exactly: OK", timeout=15.0)
        elif prov == "groq":
            r = ai_collaborator._query_groq("Reply with exactly: OK", timeout=15.0)
        else:
            handler.respond(400, {"error": f"Unknown provider '{prov}'"})
            return True
        handler.respond(200, r.to_dict())
        return True

    # ==================== ACTIVITY HISTORY ====================
    if path == "/api/activity" and method == "GET":
        op_type = (query.get("type", [""])[0]).lower().strip()
        status_f = (query.get("status", [""])[0]).lower().strip()
        q_str = (query.get("q", [""])[0]).lower().strip()
        date_f = (query.get("date", [""])[0]).strip()
        limit = int(query.get("limit", ["100"])[0])

        events: List[Dict[str, Any]] = []
        for r in operator_engine.list_runs(limit=60):
            events.append({
                "id": r["run_id"],
                "category": "workflow",
                "title": r["user_request"],
                "detail": r.get("result_summary") or r.get("error") or r["intent"],
                "status": r["status"],
                "created_at": r["updated_at"],
                "date_str": datetime.fromtimestamp(r["updated_at"]).strftime("%Y-%m-%d %H:%M:%S"),
            })
        for a in permission_manager.get_audit_log(limit=100):
            events.append({
                "id": a["log_id"],
                "category": "tool",
                "title": a["tool_name"],
                "detail": a.get("result_summary") or a.get("error") or json.dumps(a.get("args", {})),
                "status": a["status"],
                "verified": a.get("verified", False),
                "created_at": a["created_at"],
                "date_str": datetime.fromtimestamp(a["created_at"]).strftime("%Y-%m-%d %H:%M:%S"),
            })

        try:
            from backend.scheduler.worker import background_scheduler
            for j in background_scheduler.list_jobs():
                if j.get("last_run_at"):
                    events.append({
                        "id": j["job_id"],
                        "category": "scheduled",
                        "title": j["name"],
                        "detail": j.get("last_error") or f"Runs: {j.get('run_count', 0)}",
                        "status": j["status"],
                        "created_at": float(j["last_run_at"]),
                        "date_str": datetime.fromtimestamp(float(j["last_run_at"])).strftime("%Y-%m-%d %H:%M:%S"),
                    })
        except Exception:
            pass

        filtered = []
        for ev in events:
            if op_type and ev["category"] != op_type:
                continue
            if status_f and ev["status"].lower() != status_f:
                continue
            if date_f and not ev["date_str"].startswith(date_f):
                continue
            if q_str and q_str not in f"{ev['title']} {ev['detail']}".lower():
                continue
            filtered.append(ev)

        filtered.sort(key=lambda x: -float(x["created_at"]))
        handler.respond(200, {"events": filtered[:limit]})
        return True

    # ==================== SETTINGS ====================
    if path == "/api/settings" and method == "GET":
        merged = {k: dict(v) for k, v in DEFAULT_SETTINGS.items()}
        with mark_db.connection() as conn:
            rows = conn.execute("SELECT section, settings_json FROM user_settings").fetchall()
        for r in rows:
            sec = r["section"]
            try:
                vals = json.loads(r["settings_json"] or "{}")
            except Exception:
                vals = {}
            if sec in merged and isinstance(vals, dict):
                merged[sec].update(vals)
            else:
                merged[sec] = vals

        merged["permissions"] = permission_manager.get_all_policies()
        try:
            from backend.integrations.google_workspace import google_workspace_client
            merged["integrations"] = {
                "google_workspace_configured": google_workspace_client.is_configured(),
                "openai_configured": bool(os.environ.get("OPENAI_API_KEY", "").strip()),
                "gemini_configured": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
                "groq_configured": bool(os.environ.get("GROQ_API_KEY", "").strip()),
            }
        except Exception:
            pass
        handler.respond(200, {"settings": merged})
        return True

    if path == "/api/settings" and method == "POST":
        body = read_json_fn(handler)
        if body is None:
            return True
        now = time.time()
        section = str(body.get("section", "")).strip()
        values = body.get("values")
        if section == "permissions" and isinstance(values, dict):
            for scope, pol in values.items():
                permission_manager.set_policy(scope, str(pol))
            handler.respond(200, {"status": "ok", "section": "permissions", "values": permission_manager.get_all_policies()})
            return True

        if not section or not isinstance(values, dict):
            handler.respond(400, {"error": "section and values object are required"})
            return True

        with mark_db.connection() as conn:
            existing = conn.execute("SELECT settings_json FROM user_settings WHERE section = ?", (section,)).fetchone()
            cur = json.loads(existing["settings_json"]) if existing else dict(DEFAULT_SETTINGS.get(section, {}))
            cur.update(values)
            conn.execute(
                "INSERT OR REPLACE INTO user_settings (section, settings_json, updated_at) VALUES (?, ?, ?)",
                (section, json.dumps(cur), now),
            )

        if section == "ai_models":
            from backend.model_router import model_router
            if values.get("local_model"):
                os.environ["MODEL"] = str(values["local_model"])
            if values.get("performance_mode"):
                model_router.set_performance_mode(str(values["performance_mode"]))

        handler.respond(200, {"status": "ok", "section": section, "values": cur})
        return True

    return False
