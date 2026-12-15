"""
Mark Backend Process Supervisor & Self-Recovery Daemon
Manages backend lifecycle, prevents port conflicts, detects crashes, captures diagnostic logs,
and exposes a secure loopback-only control API on 127.0.0.1:8766.
"""

import collections
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

try:
    import psutil
except ImportError:
    psutil = None

SUPERVISOR_HOST = "127.0.0.1"
SUPERVISOR_PORT = 8766
BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 8765
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_SCRIPT = PROJECT_ROOT / "app.py"

ALLOWED_ORIGINS = {
    f"http://127.0.0.1:{BACKEND_PORT}",
    f"http://localhost:{BACKEND_PORT}",
    f"http://127.0.0.1:{SUPERVISOR_PORT}",
    f"http://localhost:{SUPERVISOR_PORT}",
}

ALLOWED_HOSTS = {
    f"127.0.0.1:{SUPERVISOR_PORT}",
    f"localhost:{SUPERVISOR_PORT}",
    "127.0.0.1",
    "localhost",
}


class ProcessManager:
    """Manages the backend server child process, its lifecycle, and health verification."""

    def __init__(
        self,
        script_path: Path = BACKEND_SCRIPT,
        host: str = BACKEND_HOST,
        port: int = BACKEND_PORT,
        max_restarts: int = 5,
        restart_window_seconds: float = 60.0,
    ):
        self.script_path = script_path
        self.host = host
        self.port = port
        self.max_restarts = max_restarts
        self.restart_window_seconds = restart_window_seconds

        self.lock = threading.Lock()
        self.process: Optional[subprocess.Popen] = None
        self.external_pid: Optional[int] = None
        self.logs: collections.deque = collections.deque(maxlen=300)
        self.reader_thread: Optional[threading.Thread] = None

        self.restart_history: collections.deque = collections.deque(maxlen=50)
        self.start_time: Optional[float] = None
        self.last_crash_time: Optional[float] = None
        self.last_crash_exitcode: Optional[int] = None
        self.is_restarting: bool = False
        self.events_log_path: Path = PROJECT_ROOT / "data" / "supervisor_events.jsonl"
        self.recent_events: collections.deque = collections.deque(maxlen=50)

    def record_event(self, event_type: str, reason: str = "", pid: Optional[int] = None, exit_code: Optional[int] = None) -> None:
        entry = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "epoch": time.time(),
            "event_type": event_type,
            "pid": pid,
            "exit_code": exit_code,
            "reason": reason,
        }
        self.recent_events.append(entry)
        try:
            self.events_log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.events_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception:
            pass

    def is_port_bound(self) -> bool:
        """Checks if port 8765 is actively bound/listening."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.4)
            result = s.connect_ex((self.host, self.port))
            return result == 0

    def check_health(self, timeout: float = 1.2) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Queries backend /api/health to confirm genuine service readiness."""
        url = f"http://{self.host}:{self.port}/api/health"
        req = Request(url, headers={"User-Agent": "Mark-Supervisor/1.0"})
        try:
            with urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    return (data.get("status") == "ok", data)
                return (False, None)
        except Exception:
            return (False, None)

    def find_pids_on_port(self) -> List[int]:
        """Finds any PIDs listening on or connected to the backend port."""
        pids = []
        if psutil is not None:
            try:
                for conn in psutil.net_connections(kind="tcp"):
                    if conn.laddr and conn.laddr.port == self.port:
                        if conn.status == psutil.CONN_LISTEN and conn.pid:
                            pids.append(conn.pid)
            except Exception:
                pass
        
        # Fallback to netstat if psutil didn't find anything
        if not pids and sys.platform == "win32":
            try:
                out = subprocess.check_output(
                    ["netstat", "-ano", "-p", "tcp"],
                    text=True,
                    errors="ignore"
                )
                for line in out.splitlines():
                    if f":{self.port}" in line and "LISTENING" in line:
                        parts = line.strip().split()
                        if parts:
                            try:
                                pid = int(parts[-1])
                                if pid > 0 and pid not in pids:
                                    pids.append(pid)
                            except ValueError:
                                pass
            except Exception:
                pass
        return pids

    def kill_stale_processes(self) -> None:
        """Terminates any stale/unresponsive processes holding the backend port."""
        pids = self.find_pids_on_port()
        current_pid = os.getpid()
        for pid in pids:
            if pid == current_pid:
                continue
            try:
                if psutil is not None:
                    p = psutil.Process(pid)
                    p.terminate()
                    try:
                        p.wait(timeout=2)
                    except psutil.TimeoutExpired:
                        p.kill()
                else:
                    if sys.platform == "win32":
                        subprocess.run(["taskkill", "/F", "/PID", str(pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    else:
                        os.kill(pid, signal.SIGKILL)
            except Exception:
                pass

        # Wait briefly for port release
        t0 = time.time()
        while time.time() - t0 < 3.0:
            if not self.is_port_bound():
                break
            time.sleep(0.2)

    def _stream_logs(self, proc: subprocess.Popen) -> None:
        """Worker thread to consume stdout and stderr lines into circular buffer."""
        try:
            for line in iter(proc.stdout.readline, ""):
                if not line:
                    break
                stripped = line.rstrip()
                self.logs.append(stripped)
        except Exception:
            pass
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass

    def is_running(self) -> bool:
        """Returns True if the backend process or external process is alive and responsive."""
        if self.process is not None:
            if self.process.poll() is None:
                return True
            else:
                self.last_crash_exitcode = self.process.returncode
                self.last_crash_time = time.time()
                self.process = None

        # Check if an external backend process is answering health checks
        healthy, _ = self.check_health(timeout=0.6)
        if healthy:
            pids = self.find_pids_on_port()
            self.external_pid = pids[0] if pids else None
            return True

        self.external_pid = None
        return False

    def is_rate_limited(self) -> Tuple[bool, float]:
        """
        Enforces exponential backoff / rate-limiting against restart loops.
        Returns (is_limited, time_remaining_seconds).
        """
        now = time.time()
        # Prune old timestamps
        while self.restart_history and (now - self.restart_history[0]) > self.restart_window_seconds:
            self.restart_history.popleft()

        if len(self.restart_history) >= self.max_restarts:
            remaining = self.restart_window_seconds - (now - self.restart_history[0])
            return (True, max(0.5, remaining))
        return (False, 0.0)

    def start(self, force: bool = False) -> Dict[str, Any]:
        """
        Starts the backend process if not already running.
        Prevents multiple instances from starting concurrently.
        """
        with self.lock:
            # Check if already running and healthy
            if not force and self.is_running():
                healthy, data = self.check_health(timeout=1.0)
                if healthy:
                    pid = self.process.pid if self.process else self.external_pid
                    return {
                        "status": "already_running",
                        "pid": pid,
                        "healthy": True,
                        "message": "Backend is already running and healthy.",
                    }

            limited, remaining = self.is_rate_limited()
            if limited and not force:
                return {
                    "status": "rate_limited",
                    "error": f"Restart rate limit exceeded ({self.max_restarts} in {self.restart_window_seconds}s). Cooling down for {remaining:.1f}s.",
                    "cooldown_remaining": round(remaining, 1),
                }

            # Clear port conflicts
            self.kill_stale_processes()

            # Record restart timestamp
            self.restart_history.append(time.time())
            self.is_restarting = True

            try:
                creationflags = 0
                if sys.platform == "win32":
                    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP

                env = os.environ.copy()
                env["PYTHONUNBUFFERED"] = "1"

                self.process = subprocess.Popen(
                    [sys.executable, str(self.script_path)],
                    cwd=str(self.script_path.parent),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=creationflags,
                    env=env,
                )

                self.start_time = time.time()
                self.external_pid = None

                # Spawn log reader thread
                self.reader_thread = threading.Thread(
                    target=self._stream_logs,
                    args=(self.process,),
                    daemon=True,
                )
                self.reader_thread.start()

                self.logs.append(f"[Supervisor] Spawned backend app.py (PID {self.process.pid}) at {time.strftime('%X')}.")
            except Exception as exc:
                self.is_restarting = False
                error_msg = f"Failed to spawn backend process: {exc}"
                self.logs.append(f"[Supervisor] {error_msg}")
                return {"status": "error", "error": error_msg}

            return {
                "status": "starting",
                "pid": self.process.pid,
                "message": "Backend process launched. Initializing...",
            }

    def wait_until_ready(self, timeout: float = 25.0) -> Tuple[bool, Dict[str, Any]]:
        """Polls until backend /api/health returns ok or process crashes/times out."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.process and self.process.poll() is not None:
                # Process crashed early
                self.is_restarting = False
                self.last_crash_exitcode = self.process.returncode
                self.last_crash_time = time.time()
                diagnostic = self.diagnose_failure()
                return (False, {
                    "status": "crashed",
                    "exit_code": self.process.returncode,
                    "diagnostic": diagnostic,
                    "error": diagnostic.get("summary", "Backend crashed during startup."),
                })

            healthy, health_data = self.check_health(timeout=1.0)
            if healthy:
                self.is_restarting = False
                return (True, {
                    "status": "ok",
                    "pid": self.process.pid if self.process else self.external_pid,
                    "health": health_data,
                    "elapsed": round(time.time() - t0, 2),
                })
            time.sleep(0.4)

        self.is_restarting = False
        diagnostic = self.diagnose_failure()
        return (False, {
            "status": "timeout",
            "diagnostic": diagnostic,
            "error": "Backend did not respond to health checks within timeout window.",
        })

    def stop(self) -> Dict[str, Any]:
        """Stops the backend process cleanly."""
        with self.lock:
            pid = self.process.pid if self.process else self.external_pid
            if self.process is not None:
                try:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=4.0)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait(timeout=2.0)
                except Exception:
                    pass
                self.process = None

            self.kill_stale_processes()
            self.external_pid = None
            self.is_restarting = False
            self.logs.append(f"[Supervisor] Backend process (PID {pid}) stopped at {time.strftime('%X')}.")
            return {"status": "stopped", "message": "Backend stopped."}

    def restart(self, wait_ready: bool = True, timeout: float = 25.0, explicit_user_action: bool = True, reason: str = "explicit_restart") -> Dict[str, Any]:
        """
        Restarts the backend ONLY on explicit authorized request or genuine offline crash recovery.
        Never terminates a healthy, responsive backend for unintended automated polling glitches.
        """
        if not explicit_user_action and self.is_running():
            healthy, health_data = self.check_health(timeout=2.5)
            if healthy:
                self.record_event("BLOCKED_AUTO_RESTART", reason=f"Blocked non-explicit restart ({reason}) while backend healthy", pid=self.process.pid if self.process else self.external_pid)
                return {
                    "status": "already_running",
                    "state": "CONNECTED",
                    "pid": self.process.pid if self.process else self.external_pid,
                    "message": "Backend is healthy and busy; automatic restart suppressed by shutdown policy.",
                    "health": health_data,
                }

        self.record_event("RESTART_INITIATED", reason=reason, pid=self.process.pid if self.process else self.external_pid, exit_code=self.last_crash_exitcode)
        self.stop()
        start_result = self.start(force=True)
        if start_result.get("status") not in ("starting", "already_running"):
            return start_result

        if not wait_ready:
            return start_result

        ready, ready_result = self.wait_until_ready(timeout=timeout)
        if ready:
            return {
                "status": "ok",
                "state": "CONNECTED",
                "pid": ready_result.get("pid"),
                "message": "Backend successfully restarted and verified healthy.",
                "details": ready_result,
            }
        else:
            return {
                "status": "failed",
                "state": "RECOVERY_FAILED",
                "error": ready_result.get("error"),
                "diagnostic": ready_result.get("diagnostic"),
                "logs": list(self.logs)[-25:],
            }

    def diagnose_failure(self) -> Dict[str, Any]:
        """Analyzes recent logs to determine exact root-cause failure signatures."""
        log_text = "\n".join(list(self.logs)[-50:])

        if re.search(r"ModuleNotFoundError|ImportError", log_text, re.I):
            mod_match = re.search(r"(?:No module named|cannot import name)\s+['\"]?([a-zA-Z0-9_\.]+)['\"]?", log_text)
            mod_name = mod_match.group(1) if mod_match else "unknown"
            return {
                "category": "MISSING_DEPENDENCY",
                "summary": f"Missing Python dependency: '{mod_name}'.",
                "remediation": f"Install the dependency via: pip install {mod_name}",
            }

        if re.search(r"Errno 10048|Only one usage of each socket address|Address already in use", log_text, re.I):
            return {
                "category": "PORT_CONFLICT",
                "summary": f"Port {self.port} is already in use by another application.",
                "remediation": f"Terminate any stale processes occupying port {self.port}.",
            }

        if re.search(r"11434|ConnectionRefusedError.*11434|Ollama", log_text, re.I) and "pre-warm" not in log_text.lower():
            return {
                "category": "OLLAMA_OFFLINE",
                "summary": "Local Ollama server is unreachable on 127.0.0.1:11434.",
                "remediation": "Start the Ollama server by running: ollama serve",
            }

        if re.search(r"CUDA out of memory|CUBLAS_STATUS_ALLOC_FAILED", log_text, re.I):
            return {
                "category": "GPU_OUT_OF_MEMORY",
                "summary": "NVIDIA GPU ran out of VRAM while allocating model memory.",
                "remediation": "Close memory-intensive applications or switch to a lighter model quant.",
            }

        if re.search(r"SyntaxError|IndentationError", log_text, re.I):
            return {
                "category": "SYNTAX_ERROR",
                "summary": "Syntax error encountered in backend Python code.",
                "remediation": "Check the traceback in logs to resolve Python syntax errors.",
            }

        if self.last_crash_exitcode is not None:
            return {
                "category": "PROCESS_CRASH",
                "summary": f"Backend process terminated unexpectedly with exit code {self.last_crash_exitcode}.",
                "remediation": "Check recent logs for unhandled exceptions or system termination signals.",
            }

        return {
            "category": "UNKNOWN_ERROR",
            "summary": "Backend is unresponsive or taking longer than expected to initialize.",
            "remediation": "Inspect backend logs for initialization bottlenecks or timeouts.",
        }

    def get_status(self) -> Dict[str, Any]:
        """Returns comprehensive status metadata for UI and telemetry."""
        running = self.is_running()
        healthy, health_data = self.check_health(timeout=0.6) if running else (False, None)
        pid = self.process.pid if self.process else self.external_pid
        uptime = round(time.time() - self.start_time, 1) if (running and self.start_time) else 0.0

        state = "CONNECTED" if healthy else ("INITIALIZING" if (running and self.is_restarting) else ("RUNNING" if running else ("CRASHED" if self.last_crash_exitcode is not None else "STOPPED")))

        limited, remaining = self.is_rate_limited()
        if limited:
            state = "RATE_LIMITED"

        return {
            "supervisor": "online",
            "backend_running": running,
            "backend_healthy": healthy,
            "backend_pid": pid,
            "state": state,
            "uptime_seconds": uptime,
            "restarts_recent": len(self.restart_history),
            "is_rate_limited": limited,
            "rate_limit_cooldown": round(remaining, 1) if limited else 0.0,
            "model": health_data.get("model") if health_data else "Unknown",
            "last_crash_exitcode": self.last_crash_exitcode,
            "last_error": self.diagnose_failure() if not healthy and (not running or self.last_crash_exitcode is not None) else None,
        }


# Global process manager singleton
manager = ProcessManager()


class SupervisorHandler(BaseHTTPRequestHandler):
    """Loopback-only HTTP control API for Mark Supervisor."""

    def _is_authorized(self) -> bool:
        """Validates that request strictly originates from loopback and allowed origins."""
        host = self.headers.get("Host", "").strip().lower()
        server_port = getattr(getattr(self, "server", None), "server_port", SUPERVISOR_PORT)
        allowed_hosts = {
            f"127.0.0.1:{server_port}",
            f"localhost:{server_port}",
            f"127.0.0.1:{SUPERVISOR_PORT}",
            f"localhost:{SUPERVISOR_PORT}",
            "127.0.0.1",
            "localhost",
        }
        if host not in allowed_hosts:
            return False

        origin = self.headers.get("Origin")
        if origin:
            origin = origin.strip().lower()
            allowed_origins = {
                f"http://127.0.0.1:{BACKEND_PORT}",
                f"http://localhost:{BACKEND_PORT}",
                f"http://127.0.0.1:{server_port}",
                f"http://localhost:{server_port}",
                f"http://127.0.0.1:{SUPERVISOR_PORT}",
                f"http://localhost:{SUPERVISOR_PORT}",
            }
            if origin not in allowed_origins:
                return False

        # Verify client address is loopback
        client_ip = self.client_address[0]
        if client_ip not in ("127.0.0.1", "::1", "localhost"):
            return False

        return True

    def _send_cors_headers(self) -> None:
        origin = self.headers.get("Origin", f"http://127.0.0.1:{BACKEND_PORT}")
        if origin.lower() in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
        else:
            self.send_header("Access-Control-Allow-Origin", f"http://127.0.0.1:{BACKEND_PORT}")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Max-Age", "86400")

    def _send_json(self, status_code: int, data: Dict[str, Any]) -> None:
        payload = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(payload)

    def do_OPTIONS(self) -> None:
        if not self._is_authorized():
            self.send_response(403)
            self.end_headers()
            return
        self.send_response(204)
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self) -> None:
        if not self._is_authorized():
            self._send_json(403, {"error": "Forbidden: Request origin or host is unauthorized."})
            return

        path = self.path.split("?")[0].rstrip("/")

        if path in ("", "/api/supervisor/health"):
            self._send_json(200, {"status": "ok", "service": "Mark-Supervisor"})
        elif path == "/api/supervisor/status":
            self._send_json(200, manager.get_status())
        elif path == "/api/supervisor/logs":
            self._send_json(200, {
                "logs": list(manager.logs)[-100:],
                "diagnostics": manager.diagnose_failure(),
            })
        else:
            self._send_json(404, {"error": "Endpoint not found."})

    def do_POST(self) -> None:
        if not self._is_authorized():
            self._send_json(403, {"error": "Forbidden: Request origin or host is unauthorized."})
            return

        path = self.path.split("?")[0].rstrip("/")

        if path == "/api/supervisor/restart":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length)) if length > 0 else {}
            except Exception:
                payload = {}
            explicit = bool(payload.get("explicit_user_action", False))
            reason = str(payload.get("reason", "manual_ui_reconnect" if explicit else "automated_probe"))
            result = manager.restart(wait_ready=True, explicit_user_action=explicit, reason=reason)
            status_code = 200 if result.get("status") in ("ok", "already_running") else 500
            self._send_json(status_code, result)
        elif path == "/api/supervisor/start":
            result = manager.start(force=False)
            status_code = 200 if result.get("status") in ("starting", "already_running") else 500
            self._send_json(status_code, result)
        elif path == "/api/supervisor/stop":
            result = manager.stop()
            self._send_json(200, result)
        else:
            self._send_json(404, {"error": "Endpoint not found."})

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress routine console clutter
        pass


def run_supervisor(port: int = SUPERVISOR_PORT) -> None:
    """Entrypoint to run the supervisor HTTP daemon."""
    server = ThreadingHTTPServer((SUPERVISOR_HOST, port), SupervisorHandler)
    print(f"[Mark Supervisor] Listening on http://{SUPERVISOR_HOST}:{port}")
    print("[Mark Supervisor] Local process self-recovery service operational.")

    # Check if backend is already running; if not, adopt or start it
    if manager.is_running():
        print(f"[Mark Supervisor] Detected active backend on port {BACKEND_PORT}.")
    else:
        print("[Mark Supervisor] Backend is not currently running. Ready for start/restart commands.")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Mark Supervisor] Shutting down supervisor daemon...")
    finally:
        server.server_close()


if __name__ == "__main__":
    run_supervisor()
