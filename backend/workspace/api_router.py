"""
Workspace HTTP & SSE API Router (Section 13).
Enforces server-side authorization and canonical path/command confinement on every request.
"""

import json
from pathlib import Path
import queue
import re
import time
from typing import Any, Callable, Dict, Optional
from urllib.parse import parse_qs, urlparse

from backend.controller.tools import WorkspaceToolError
from backend.model_router.lifecycle import model_lifecycle_manager
from backend.workspace.agent_runner import workspace_agent_runner
from backend.workspace.git_ops import workspace_git_manager
from backend.workspace.registry import workspace_registry
from backend.workspace.scanner import project_scanner, workspace_memory_mgr
from backend.workspace.security import WorkspaceSecurityError
from backend.workspace.terminal import detect_available_tools, workspace_process_manager


def _read_json_body(handler: Any, max_bytes: int = 5_000_000) -> Dict[str, Any]:
    length = int(handler.headers.get("Content-Length", "0"))
    if length <= 0:
        return {}
    if length > max_bytes:
        raise ValueError("Request payload too large")
    raw = handler.rfile.read(length)
    return json.loads(raw.decode("utf-8")) if raw else {}


def handle_workspace_api(
    handler: Any,
    method: str,
    auth_fn: Callable[[Any], bool],
) -> bool:
    """
    Dispatches `/api/workspaces...` requests.
    Returns True if the request path matched `/api/workspaces*`, False otherwise.
    """
    parsed = urlparse(handler.path)
    clean_path = parsed.path.rstrip("/") or "/"
    if not clean_path.startswith("/api/workspaces"):
        return False

    if not auth_fn(handler):
        handler.respond(403, {"error": "Forbidden"})
        return True

    qs = parse_qs(parsed.query)
    rest = clean_path[len("/api/workspaces"):].strip("/")
    parts = [p for p in rest.split("/") if p] if rest else []

    try:
        # GET /api/workspaces
        if method == "GET" and not parts:
            handler.respond(200, {
                "workspaces": workspace_registry.list_workspaces(),
                "tools": detect_available_tools(),
            })
            return True

        # POST /api/workspaces/select-folder
        if method == "POST" and len(parts) == 1 and parts[0] == "select-folder":
            payload = _read_json_body(handler)
            chosen_path = str(payload.get("path", "")).strip()
            if not chosen_path:
                chosen_path = workspace_registry.open_native_folder_dialog(
                    initial_dir=payload.get("initial_dir")
                ) or ""
            if not chosen_path:
                handler.respond(200, {"cancelled": True, "workspace": None})
                return True
            ws = workspace_registry.register_workspace(
                chosen_path,
                name=payload.get("name"),
                trusted_mode=bool(payload.get("trusted_mode", True)),
                create_if_missing=bool(payload.get("create_if_missing", False)),
            )
            scan = project_scanner.scan_and_index(ws["workspace_id"], Path(ws["root_path"]))
            workspace_memory_mgr.reconcile_with_disk(ws["workspace_id"], Path(ws["root_path"]))
            handler.respond(200, {"cancelled": False, "workspace": ws, "scan": scan})
            return True

        # POST /api/workspaces (explicit path registration)
        if method == "POST" and not parts:
            payload = _read_json_body(handler)
            folder = str(payload.get("path", "")).strip()
            ws = workspace_registry.register_workspace(
                folder_path=folder,
                name=payload.get("name"),
                trusted_mode=bool(payload.get("trusted_mode", True)),
                create_if_missing=bool(payload.get("create_if_missing", False)),
            )
            scan = project_scanner.scan_and_index(ws["workspace_id"], Path(ws["root_path"]))
            workspace_memory_mgr.reconcile_with_disk(ws["workspace_id"], Path(ws["root_path"]))
            handler.respond(200, {"status": "ok", "workspace": ws, "scan": scan})
            return True

        if not parts:
            handler.respond(405, {"error": f"Method {method} not allowed"})
            return True

        ws_id = parts[0]
        sub = parts[1] if len(parts) > 1 else ""

        # DELETE /api/workspaces/{id}
        if method == "DELETE" and not sub:
            ok = workspace_registry.delete_workspace(ws_id)
            handler.respond(200 if ok else 404, {"deleted": ok, "workspace_id": ws_id})
            return True

        ws = workspace_registry.get_workspace(ws_id)
        if not ws:
            handler.respond(404, {"error": f"Workspace '{ws_id}' not found"})
            return True
        ws_root = Path(ws["root_path"])

        # GET /api/workspaces/{id}/tree
        if method == "GET" and sub == "tree":
            tree = project_scanner.build_tree(ws_root)
            scan = project_scanner.scan_and_index(ws_id, ws_root)
            git_st = workspace_git_manager.get_status(ws_root)
            handler.respond(200, {"workspace": ws, "tree": tree, "scan": scan, "git": git_st})
            return True

        # GET /api/workspaces/{id}/file?path=...
        if method == "GET" and sub == "file":
            rel_path = qs.get("path", [""])[0]
            tools = workspace_registry.get_tools(ws_id)
            content = tools.read_file(rel_path)
            handler.respond(200, {"path": rel_path, "content": content, "workspace_id": ws_id})
            return True

        # PUT /api/workspaces/{id}/file
        if method == "PUT" and sub == "file":
            payload = _read_json_body(handler, max_bytes=10_000_000)
            tools = workspace_registry.get_tools(ws_id)
            if payload.get("mkdir") and payload.get("path"):
                tools.create_directory(str(payload["path"]))
                handler.respond(200, {"status": "ok", "action": "mkdir", "path": payload["path"]})
                return True
            if payload.get("old_path") and payload.get("new_path"):
                tools.rename_file(str(payload["old_path"]), str(payload["new_path"]))
                project_scanner.scan_and_index(ws_id, ws_root)
                handler.respond(200, {"status": "ok", "action": "rename", "old_path": payload["old_path"], "new_path": payload["new_path"]})
                return True
            rel_path = str(payload.get("path", "")).strip()
            content = str(payload.get("content", ""))
            tools.write_file(rel_path, content)
            project_scanner.scan_and_index(ws_id, ws_root)
            handler.respond(200, {"status": "ok", "action": "write", "path": rel_path, "bytes": len(content)})
            return True

        # DELETE /api/workspaces/{id}/file?path=...
        if method == "DELETE" and sub == "file":
            rel_path = qs.get("path", [""])[0]
            recursive = qs.get("recursive", ["false"])[0].lower() in ("1", "true", "yes")
            tools = workspace_registry.get_tools(ws_id)
            tools.delete_file(rel_path, recursive=recursive)
            project_scanner.scan_and_index(ws_id, ws_root)
            handler.respond(200, {"status": "ok", "deleted": rel_path})
            return True

        # POST /api/workspaces/{id}/search
        if method == "POST" and sub == "search":
            payload = _read_json_body(handler)
            q = str(payload.get("query", ""))
            project_scanner.scan_and_index(ws_id, ws_root)
            results = project_scanner.search_workspace(ws_id, ws_root, q)
            handler.respond(200, results)
            return True

        # POST /api/workspaces/{id}/execute
        if method == "POST" and sub == "execute":
            payload = _read_json_body(handler)
            cmd = payload.get("command", "")
            session_id = str(payload.get("session_id", "term_1") or "term_1")
            is_server = bool(payload.get("is_server", False))
            wait_sync = bool(payload.get("wait", not is_server))
            timeout = float(payload.get("timeout", 30.0))
            approved = bool(payload.get("approved", False))
            try:
                if wait_sync and not is_server:
                    out = workspace_process_manager.run_sync(
                        ws_id, ws_root, cmd, session_id=session_id, timeout=timeout, approved=approved
                    )
                    workspace_registry.record_audit(ws_id, "execute_sync", str(cmd)[:180], "ok", {"exit_code": out.get("exit_code")})
                    handler.respond(200, out)
                else:
                    mp = workspace_process_manager.start_command(
                        ws_id, ws_root, cmd, session_id=session_id, is_server=is_server,
                        timeout=timeout if not is_server else None, approved=approved,
                    )
                    workspace_registry.record_audit(ws_id, "execute_bg", str(cmd)[:180], "started", {"process_id": mp.process_id})
                    handler.respond(200, mp.to_dict())
            except WorkspaceSecurityError as sec_err:
                if getattr(sec_err, "is_natural_language_task", False):
                    handler.respond(400, {
                        "error": str(sec_err),
                        "is_natural_language_task": True,
                        "requires_approval": False,
                    })
                elif sec_err.requires_approval:
                    apr = workspace_registry.create_approval_request(ws_id, str(cmd), str(sec_err))
                    handler.respond(403, {"error": str(sec_err), "requires_approval": True, "approval": apr})
                else:
                    handler.respond(403, {"error": str(sec_err)})
            return True

        # GET /api/workspaces/{id}/processes
        if method == "GET" and sub == "processes":
            handler.respond(200, {"processes": workspace_process_manager.list_processes(ws_id)})
            return True

        # POST /api/workspaces/{id}/stop-process
        if method == "POST" and sub == "stop-process":
            payload = _read_json_body(handler)
            pid = str(payload.get("process_id", "")).strip()
            stopped = workspace_process_manager.stop_process(ws_id, pid)
            handler.respond(200 if stopped else 404, {"stopped": stopped, "process_id": pid})
            return True

        # GET /api/workspaces/{id}/diff
        if method == "GET" and sub == "diff":
            rel_path = qs.get("path", [None])[0]
            git_st = workspace_git_manager.get_status(ws_root)
            diff_res = workspace_git_manager.get_diff(ws_root, rel_path=rel_path)
            handler.respond(200, {"git": git_st, **diff_res})
            return True

        # POST /api/workspaces/{id}/git
        if method == "POST" and sub == "git":
            payload = _read_json_body(handler)
            op = str(payload.get("action", "")).strip().lower()
            if op == "commit":
                res = workspace_git_manager.commit(ws_root, str(payload.get("message", "")), payload.get("files"))
            elif op == "switch_branch":
                res = workspace_git_manager.switch_branch(ws_root, str(payload.get("branch", "")), create=bool(payload.get("create", False)))
            elif op == "pull":
                res = workspace_git_manager.pull(ws_root)
            elif op == "push":
                res = workspace_git_manager.push(ws_root)
            else:
                handler.respond(400, {"error": f"Unknown git action: {op}"})
                return True
            workspace_registry.record_audit(ws_id, f"git_{op}", str(payload.get("branch") or payload.get("message", ""))[:120], "ok" if res.get("ok") else "error")
            handler.respond(200 if res.get("ok") else 400, res)
            return True

        # GET /api/workspaces/{id}/memory
        if method == "GET" and sub == "memory":
            mem = workspace_memory_mgr.get_memory(ws_id, ws_root)
            audit = workspace_registry.get_audit_log(ws_id, limit=40)
            approvals = workspace_registry.list_approvals(ws_id)
            runs = workspace_agent_runner.get_workspace_runs(ws_id)
            handler.respond(200, {
                "memory": mem,
                "audit_log": audit,
                "approvals": approvals,
                "runs": runs,
            })
            return True

        # POST /api/workspaces/{id}/approvals
        if method == "POST" and sub == "approvals":
            payload = _read_json_body(handler)
            apr_id = str(payload.get("approval_id", "")).strip()
            decision = str(payload.get("decision", "denied")).strip().lower()
            rec = workspace_registry.resolve_approval(ws_id, apr_id, decision)
            if not rec:
                handler.respond(404, {"error": "Approval record not found"})
                return True
            exec_res = None
            if decision == "approved":
                out = workspace_process_manager.run_sync(ws_id, ws_root, rec["command_text"], approved=True)
                exec_res = out
            handler.respond(200, {"approval": rec, "execution": exec_res})
            return True

        # GET /api/workspaces/{id}/events (SSE stream)
        if method == "GET" and sub == "events":
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
            handler.send_header("Cache-Control", "no-cache")
            handler.send_header("X-Accel-Buffering", "no")
            handler.send_header("Connection", "close")
            handler.end_headers()
            q = workspace_process_manager.subscribe(ws_id)
            try:
                init_evt = {
                    "type": "connected",
                    "workspace_id": ws_id,
                    "processes": workspace_process_manager.list_processes(ws_id),
                }
                handler.wfile.write(f"data: {json.dumps(init_evt)}\n\n".encode("utf-8"))
                handler.wfile.flush()
                while True:
                    try:
                        evt = q.get(timeout=15.0)
                        handler.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                        handler.wfile.flush()
                    except queue.Empty:
                        handler.wfile.write(b": keepalive\n\n")
                        handler.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, ConnectionError, OSError):
                pass
            finally:
                workspace_process_manager.unsubscribe(ws_id, q)
            return True

        # GET /api/workspaces/{id}/lifecycle
        if method == "GET" and sub == "lifecycle":
            handler.respond(200, model_lifecycle_manager.get_status())
            return True

        # POST /api/workspaces/{id}/agent/cancel
        if method == "POST" and sub == "agent" and len(parts) >= 3 and parts[2] == "cancel":
            payload = _read_json_body(handler)
            res = workspace_agent_runner.cancel_run(ws_id, run_id=payload.get("run_id"))
            handler.respond(200, res)
            return True

        # POST /api/workspaces/{id}/agent/resume
        if method == "POST" and sub == "agent" and len(parts) >= 3 and parts[2] == "resume":
            payload = _read_json_body(handler)
            res = workspace_agent_runner.resume_run(ws_id, plan_id=payload.get("plan_id"))
            handler.respond(200, res)
            return True

        # POST /api/workspaces/{id}/agent
        if method == "POST" and sub == "agent":
            payload = _read_json_body(handler)
            prompt = str(payload.get("prompt") or payload.get("message") or "").strip()
            if not prompt:
                handler.respond(400, {"error": "Prompt is required"})
                return True
            stream_req = bool(payload.get("stream", False))
            always_search = bool(payload.get("always_search", False))
            benchmark_mode = str(payload.get("benchmark_mode", "") or "")

            if not stream_req:
                out = workspace_agent_runner.execute_prompt(
                    workspace_id=ws_id,
                    prompt=prompt,
                    history=payload.get("history"),
                    always_search=always_search,
                    benchmark_mode=benchmark_mode,
                )
                handler.respond(200, out)
                return True

            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
            handler.send_header("Cache-Control", "no-cache")
            handler.send_header("X-Accel-Buffering", "no")
            handler.send_header("Connection", "close")
            handler.end_headers()

            def _send_sse(obj: Dict[str, Any]) -> None:
                try:
                    handler.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                    handler.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, ConnectionError, OSError):
                    pass

            out = workspace_agent_runner.execute_prompt(
                workspace_id=ws_id,
                prompt=prompt,
                history=payload.get("history"),
                always_search=always_search,
                benchmark_mode=benchmark_mode,
                emit_fn=_send_sse,
            )
            _send_sse({"type": "done", "done": True, **out})
            return True

        handler.respond(404, {"error": f"Unknown workspace endpoint: {clean_path}"})
        return True
    except (WorkspaceSecurityError, WorkspaceToolError) as sec:
        handler.respond(403, {"error": str(sec), "requires_approval": getattr(sec, "requires_approval", False)})
        return True
    except ValueError as ve:
        handler.respond(400, {"error": str(ve)})
        return True
    except Exception as exc:
        handler.respond(500, {"error": f"Workspace error: {exc}"})
        return True
