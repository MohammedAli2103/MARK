"""
Mark Assistant Unified Launcher & Process Guardian
Starts and monitors the Process Supervisor (8766) and the Mark Core Backend (8765).
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parent
SUPERVISOR_SCRIPT = PROJECT_ROOT / "backend" / "supervisor.py"
SUPERVISOR_URL = "http://127.0.0.1:8766"
BACKEND_URL = "http://127.0.0.1:8765"


def check_url(url: str, timeout: float = 1.0) -> bool:
    try:
        req = Request(url, headers={"User-Agent": "Mark-Launcher/1.0"})
        with urlopen(req, timeout=timeout) as resp:
            return resp.status in (200, 204)
    except Exception:
        return False


def post_json(url: str, timeout: float = 30.0) -> dict:
    try:
        req = Request(url, data=b"{}", headers={"User-Agent": "Mark-Launcher/1.0", "Content-Type": "application/json"})
        with urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


def main():
    print("=" * 64)
    print(" MARK AI ASSISTANT -- LOCAL SYSTEM LAUNCHER")
    print("=" * 64)

    # 1. Check Ollama
    ollama_ok = check_url("http://127.0.0.1:11434/api/tags", timeout=1.0)
    if ollama_ok:
        print("[OK] Local Ollama service detected on 127.0.0.1:11434.")
    else:
        print("[WARN] Local Ollama service is not responding on 127.0.0.1:11434.")
        print("       (Mark can still start, but LLM reasoning will require Ollama).")

    # 2. Check / Start Supervisor
    supervisor_proc = None
    if not check_url(f"{SUPERVISOR_URL}/api/supervisor/health", timeout=0.8):
        print("[*] Starting Local Process Supervisor on 127.0.0.1:8766...")
        creationflags = 0
        if sys.platform == "win32":
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP
        supervisor_proc = subprocess.Popen(
            [sys.executable, str(SUPERVISOR_SCRIPT)],
            cwd=str(PROJECT_ROOT),
            creationflags=creationflags,
        )
        # Wait for supervisor ready
        t0 = time.time()
        while time.time() - t0 < 6.0:
            if check_url(f"{SUPERVISOR_URL}/api/supervisor/health", timeout=0.5):
                break
            time.sleep(0.3)

    if not check_url(f"{SUPERVISOR_URL}/api/supervisor/health", timeout=1.0):
        print("[ERROR] Failed to start supervisor on 127.0.0.1:8766. Aborting.")
        sys.exit(1)

    print("[OK] Process Supervisor is active on 127.0.0.1:8766.")

    # 3. Check / Start Backend via Supervisor
    if check_url(f"{BACKEND_URL}/api/health", timeout=1.0):
        print(f"[OK] Mark Backend is already running on {BACKEND_URL}.")
    else:
        print(f"[*] Commanding Supervisor to launch Mark Backend on {BACKEND_URL}...")
        resp = post_json(f"{SUPERVISOR_URL}/api/supervisor/start")
        print(f"[*] Response: {resp.get('message', resp.get('status'))}")
        print("[*] Waiting for backend to finish pre-warming and enter ready state...")

        # Poll health endpoint
        ready = False
        t0 = time.time()
        while time.time() - t0 < 30.0:
            if check_url(f"{BACKEND_URL}/api/health", timeout=1.0):
                ready = True
                break
            time.sleep(0.5)

        if ready:
            print(f"[OK] Mark Backend is fully operational on {BACKEND_URL}!")
        else:
            print("[WARN] Mark Backend is taking longer than usual to initialize.")
            print(f"       Check logs at: {SUPERVISOR_URL}/api/supervisor/logs")

    print("\n" + "=" * 64)
    print(f" HUD Interface:  {BACKEND_URL}")
    print(f" Supervisor API: {SUPERVISOR_URL}/api/supervisor/status")
    print("=" * 64)
    print("Mark is running. Press Ctrl+C to stop both backend and supervisor.\n")

    try:
        while True:
            time.sleep(2.0)
            # If we started supervisor locally and it terminated, exit
            if supervisor_proc and supervisor_proc.poll() is not None:
                print("\n[!] Supervisor process terminated. Exiting launcher.")
                break
    except KeyboardInterrupt:
        print("\n[*] Stopping Mark processes...")
    finally:
        # Stop backend via supervisor
        try:
            post_json(f"{SUPERVISOR_URL}/api/supervisor/stop", timeout=4.0)
        except Exception:
            pass

        if supervisor_proc and supervisor_proc.poll() is None:
            try:
                supervisor_proc.terminate()
                supervisor_proc.wait(timeout=2.0)
            except Exception:
                try:
                    supervisor_proc.kill()
                except Exception:
                    pass
        print("[OK] All Mark services stopped.")


if __name__ == "__main__":
    main()
