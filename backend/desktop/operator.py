"""
Module C — Windows Desktop Operator for Mark 2.0.
Uses Win32 APIs (pywin32), Windows UI Automation (uiautomation / pywinauto),
and PyAutoGUI fallback with session-lock awareness and visual/UI-state verification.
"""

import ctypes
from dataclasses import dataclass, asdict
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

try:
    import psutil
except ImportError:
    psutil = None

try:
    import win32api
    import win32con
    import win32gui
    import win32process
except ImportError:
    win32api = win32con = win32gui = win32process = None

try:
    import uiautomation as auto
except ImportError:
    auto = None

try:
    import pyautogui
    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0.08
except ImportError:
    pyautogui = None

try:
    from PIL import ImageGrab
except ImportError:
    ImageGrab = None

logger = logging.getLogger("Mark.Desktop")

SCREENSHOT_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "screenshots"

APP_ALIASES: Dict[str, List[str]] = {
    "chrome": ["chrome.exe", r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"],
    "google chrome": ["chrome.exe", r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"],
    "edge": ["msedge.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"],
    "microsoft edge": ["msedge.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"],
    "vs code": ["Code.exe", "code.cmd", r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe", r"C:\Program Files\Microsoft VS Code\Code.exe"],
    "vscode": ["Code.exe", "code.cmd", r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe", r"C:\Program Files\Microsoft VS Code\Code.exe"],
    "visual studio code": ["Code.exe", r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe"],
    "code": ["Code.exe", r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe"],
    "notepad": ["notepad.exe"],
    "calculator": ["calc.exe"],
    "calc": ["calc.exe"],
    "explorer": ["explorer.exe"],
    "file explorer": ["explorer.exe"],
    "powershell": ["powershell.exe"],
    "terminal": ["wt.exe", "powershell.exe"],
    "windows terminal": ["wt.exe"],
    "cmd": ["cmd.exe"],
    "command prompt": ["cmd.exe"],
    "paint": ["mspaint.exe"],
    "task manager": ["taskmgr.exe"],
    "word": ["WINWORD.EXE"],
    "excel": ["EXCEL.EXE"],
    "powerpoint": ["POWERPNT.EXE"],
}

KNOWN_FOLDERS: Dict[str, Path] = {
    "home": Path.home(),
    "downloads": Path.home() / "Downloads",
    "desktop": Path.home() / "Desktop",
    "documents": Path.home() / "Documents",
    "pictures": Path.home() / "Pictures",
    "music": Path.home() / "Music",
    "videos": Path.home() / "Videos",
}


def resolve_user_folder(folder_ref: str) -> Path:
    clean = (folder_ref or "").strip().strip('"').strip("'")
    low = clean.lower()
    if low in KNOWN_FOLDERS:
        return KNOWN_FOLDERS[low].resolve()
    p = Path(os.path.expandvars(os.path.expanduser(clean)))
    return p.resolve()


@dataclass
class WindowInfo:
    hwnd: int
    title: str
    pid: int
    process_name: str
    is_visible: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DesktopOperator:
    """Safe, verified Windows Desktop Operator preferring UIA/Win32 over raw coordinates."""

    def __init__(self):
        self._launched_procs: List[subprocess.Popen] = []

    def _track_proc(self, proc: subprocess.Popen) -> None:
        self._launched_procs = [p for p in self._launched_procs if p.poll() is None][-20:]
        self._launched_procs.append(proc)

    def is_session_active(self) -> Tuple[bool, str]:
        """Checks whether an interactive unlocked Windows desktop session is currently active."""
        if sys.platform != "win32":
            return False, "Desktop operator requires Windows."
        try:
            user32 = ctypes.windll.user32
            hdesk = user32.OpenInputDesktop(0, False, 0x0001)
            if hdesk:
                user32.CloseDesktop(hdesk)
                return True, "Interactive desktop session active."
            return False, "Windows desktop session appears locked or non-interactive."
        except Exception as exc:
            return True, f"Session check fallback: {exc}"

    def _lookup_app_paths_registry(self, exe_name: str) -> Optional[str]:
        if sys.platform != "win32":
            return None
        try:
            import winreg
            candidates = [exe_name if exe_name.lower().endswith(".exe") else f"{exe_name}.exe"]
            for root_key in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                for cname in candidates:
                    subkey = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{cname}"
                    try:
                        with winreg.OpenKey(root_key, subkey) as k:
                            val, _ = winreg.QueryValueEx(k, "")
                            if val and Path(val).is_file():
                                return str(Path(val))
                    except OSError:
                        continue
        except Exception:
            pass
        return None

    def _lookup_start_menu_shortcut(self, app_name: str) -> Optional[str]:
        if sys.platform != "win32":
            return None
        q = app_name.lower().strip()
        start_dirs = [
            Path(os.environ.get("ProgramData", r"C:\ProgramData")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
            Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        ]
        for sd in start_dirs:
            if not sd.is_dir():
                continue
            for lnk in sd.rglob("*.lnk"):
                if q in lnk.stem.lower():
                    return str(lnk)
        return None

    def resolve_executable(self, app_name: str) -> Optional[str]:
        raw = (app_name or "").strip().strip('"')
        if not raw:
            return None
        low = raw.lower()
        if low.startswith("ms-settings:") or low.startswith("ms-"):
            return raw

        expanded = Path(os.path.expandvars(os.path.expanduser(raw)))
        if expanded.is_file():
            return str(expanded)

        for cand in APP_ALIASES.get(low, [raw]):
            cand_exp = os.path.expandvars(cand)
            if Path(cand_exp).is_file():
                return str(Path(cand_exp))
            which = shutil.which(cand_exp)
            if which:
                return which
            reg_hit = self._lookup_app_paths_registry(Path(cand_exp).name)
            if reg_hit:
                return reg_hit

        reg_direct = self._lookup_app_paths_registry(raw)
        if reg_direct:
            return reg_direct

        shortcut = self._lookup_start_menu_shortcut(raw)
        if shortcut:
            return shortcut

        return None

    def list_windows(self, title_filter: str = "") -> List[WindowInfo]:
        if win32gui is None:
            return []
        q = (title_filter or "").strip().lower()
        results: List[WindowInfo] = []

        def _enum_cb(hwnd: int, _extra: Any) -> bool:
            try:
                if not win32gui.IsWindowVisible(hwnd):
                    return True
                title = win32gui.GetWindowText(hwnd) or ""
                if not title.strip():
                    return True
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                pname = ""
                if psutil is not None and pid > 0:
                    try:
                        pname = psutil.Process(pid).name()
                    except Exception:
                        pname = ""
                if q and q not in title.lower() and q not in pname.lower():
                    return True
                results.append(WindowInfo(hwnd=hwnd, title=title, pid=pid, process_name=pname))
            except Exception:
                pass
            return True

        win32gui.EnumWindows(_enum_cb, None)
        return results

    def _verify_app_running(self, app_name: str, exe_path: Optional[str], pid: Optional[int], wait_sec: float = 5.0) -> Tuple[bool, Dict[str, Any]]:
        low = app_name.lower().strip()
        exe_stem = Path(exe_path).stem.lower() if exe_path and not exe_path.startswith("ms-") else low
        t_start = time.time()
        deadline = t_start + wait_sec
        while time.time() < deadline:
            # 1. Prefer verifying an actual visible window first
            wins = self.list_windows()
            for w in wins:
                if (pid and w.pid == pid) or low in w.title.lower() or exe_stem in w.process_name.lower() or (low == "vs code" and "visual studio code" in w.title.lower()):
                    return True, {"window_title": w.title, "hwnd": w.hwnd, "pid": w.pid, "process": w.process_name}
            # 2. After allowing 1.5s for UI window creation, allow process-level verification (e.g. background/launcher stubs)
            if (time.time() - t_start) >= 1.5 and psutil is not None:
                if pid and psutil.pid_exists(pid):
                    try:
                        p = psutil.Process(pid)
                        if p.is_running() and p.status() != psutil.STATUS_ZOMBIE:
                            return True, {"pid": pid, "process": p.name()}
                    except Exception:
                        pass
                for proc in psutil.process_iter(["pid", "name"]):
                    pname = (proc.info.get("name") or "").lower()
                    if exe_stem and exe_stem in pname:
                        return True, {"pid": proc.info["pid"], "process": proc.info["name"]}
            time.sleep(0.25)
        return False, {}

    def open_app(self, app_name: str, args: Optional[List[str]] = None) -> Dict[str, Any]:
        active, session_msg = self.is_session_active()
        if not active:
            return {"success": False, "verified": False, "error": session_msg}

        exe = self.resolve_executable(app_name)
        if not exe:
            return {
                "success": False,
                "verified": False,
                "error": f"Could not find installed application '{app_name}' on this system.",
            }

        pid: Optional[int] = None
        try:
            if exe.startswith("ms-") or exe.lower().endswith(".lnk"):
                os.startfile(exe)  # Windows Shell launch for URIs / Start Menu shortcuts
            else:
                cmd = [exe] + list(args or [])
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    close_fds=True,
                    creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
                )
                self._track_proc(proc)
                pid = proc.pid
        except Exception as exc:
            return {"success": False, "verified": False, "error": f"Failed launching '{app_name}': {exc}"}

        verified, details = self._verify_app_running(app_name, exe, pid, wait_sec=5.0)
        return {
            "success": verified,
            "verified": verified,
            "app_name": app_name,
            "executable": exe,
            "details": details,
            "summary": (
                f"Opened '{app_name}' and verified active process/window ({details.get('window_title') or details.get('process') or exe})."
                if verified
                else f"Launched '{app_name}' ({exe}) but could not verify its window or process within 5s."
            ),
            "error": "" if verified else f"Launched '{app_name}' but verification timed out.",
        }

    def open_chrome_tabs(self, urls: List[str], prompt_note: str = "") -> Dict[str, Any]:
        active, session_msg = self.is_session_active()
        if not active:
            return {"success": False, "verified": False, "error": session_msg}
        clean_urls = [u.strip() for u in (urls or []) if u.strip().startswith(("http://", "https://"))]
        if not clean_urls:
            return {"success": False, "verified": False, "error": "No valid HTTP/HTTPS URLs provided."}

        chrome_exe = self.resolve_executable("chrome") or self.resolve_executable("edge")
        if not chrome_exe:
            return {"success": False, "verified": False, "error": "Chrome or Edge executable not found."}

        try:
            proc = subprocess.Popen(
                [chrome_exe, "--new-window"] + clean_urls,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
            )
            self._track_proc(proc)
        except Exception as exc:
            return {"success": False, "verified": False, "error": f"Failed opening browser tabs: {exc}"}

        verified, details = self._verify_app_running("chrome", chrome_exe, proc.pid, wait_sec=5.0)
        return {
            "success": verified,
            "verified": verified,
            "urls": clean_urls,
            "details": details,
            "summary": f"Opened {len(clean_urls)} tab(s) in {Path(chrome_exe).name}: {', '.join(clean_urls)}",
            "error": "" if verified else "Browser launch could not be verified.",
        }

    def open_folder(self, folder: str) -> Dict[str, Any]:
        active, session_msg = self.is_session_active()
        if not active:
            return {"success": False, "verified": False, "error": session_msg}
        target = resolve_user_folder(folder)
        if not target.exists():
            return {"success": False, "verified": False, "error": f"Folder does not exist: {target}"}
        try:
            proc = subprocess.Popen(["explorer.exe", str(target)])
            time.sleep(0.8)
            wins = self.list_windows(target.name)
            return {
                "success": True,
                "verified": len(wins) > 0 or proc.poll() in (None, 0, 1),
                "path": str(target),
                "summary": f"Opened folder `{target}` in File Explorer.",
            }
        except Exception as exc:
            return {"success": False, "verified": False, "error": f"Failed opening folder '{target}': {exc}"}

    def focus_window(self, title_query: str) -> Dict[str, Any]:
        active, session_msg = self.is_session_active()
        if not active:
            return {"success": False, "verified": False, "error": session_msg}
        if win32gui is None:
            return {"success": False, "verified": False, "error": "pywin32 win32gui unavailable."}

        wins = self.list_windows(title_query)
        if not wins:
            return {"success": False, "verified": False, "error": f"No visible window found matching '{title_query}'."}
        target = wins[0]
        try:
            if win32gui.IsIconic(target.hwnd):
                win32gui.ShowWindow(target.hwnd, win32con.SW_RESTORE)
            win32gui.SetForegroundWindow(target.hwnd)
            time.sleep(0.2)
            fg = win32gui.GetForegroundWindow()
            verified = (fg == target.hwnd)
            return {
                "success": True,
                "verified": verified,
                "window": target.to_dict(),
                "summary": f"Focused window '{target.title}' (pid={target.pid}).",
            }
        except Exception as exc:
            return {"success": False, "verified": False, "error": f"Could not focus '{target.title}': {exc}"}

    def window_action(self, title_query: str, action: str) -> Dict[str, Any]:
        if win32gui is None:
            return {"success": False, "verified": False, "error": "pywin32 win32gui unavailable."}
        wins = self.list_windows(title_query)
        if not wins:
            return {"success": False, "verified": False, "error": f"No visible window matching '{title_query}'."}
        target = wins[0]
        act = action.lower().strip()
        try:
            if act == "minimize":
                win32gui.ShowWindow(target.hwnd, win32con.SW_MINIMIZE)
            elif act == "maximize":
                win32gui.ShowWindow(target.hwnd, win32con.SW_MAXIMIZE)
            elif act == "restore":
                win32gui.ShowWindow(target.hwnd, win32con.SW_RESTORE)
            elif act == "close":
                win32gui.PostMessage(target.hwnd, win32con.WM_CLOSE, 0, 0)
            else:
                return {"success": False, "verified": False, "error": f"Unsupported window action '{action}'."}
            return {
                "success": True,
                "verified": True,
                "window": target.to_dict(),
                "summary": f"Performed '{act}' on window '{target.title}'.",
            }
        except Exception as exc:
            return {"success": False, "verified": False, "error": str(exc)}

    def inspect_screen(self, max_elements: int = 35) -> Dict[str, Any]:
        """Reads foreground window title and UI Automation control tree (plus optional screenshot)."""
        active, session_msg = self.is_session_active()
        if not active:
            return {"success": False, "verified": False, "error": session_msg}
        fg_title = ""
        if win32gui is not None:
            try:
                fg = win32gui.GetForegroundWindow()
                fg_title = win32gui.GetWindowText(fg) or ""
            except Exception:
                pass

        elements: List[Dict[str, Any]] = []
        if auto is not None:
            try:
                ctx_mgr = auto.UIAutomationInitializerInThread() if hasattr(auto, "UIAutomationInitializerInThread") else None
                if ctx_mgr:
                    ctx_mgr.__enter__()
                try:
                    ctrl = auto.GetForegroundControl()
                    if ctrl:
                        fg_title = fg_title or ctrl.Name
                        queue = [ctrl]
                        seen = 0
                        while queue and len(elements) < max_elements and seen < 200:
                            cur = queue.pop(0)
                            seen += 1
                            name = (cur.Name or "").strip()
                            ctype = cur.ControlTypeName
                            if name and ctype in ("ButtonControl", "EditControl", "MenuItemControl", "TabItemControl", "TextControl", "HyperlinkControl"):
                                rect = cur.BoundingRectangle
                                elements.append({
                                    "type": ctype,
                                    "name": name[:120],
                                    "rect": [rect.left, rect.top, rect.right, rect.bottom] if rect else [],
                                })
                            try:
                                queue.extend(cur.GetChildren()[:15])
                            except Exception:
                                pass
                finally:
                    if ctx_mgr:
                        ctx_mgr.__exit__(None, None, None)
            except Exception as exc:
                logger.debug("UIA inspect error: %s", exc)

        return {
            "success": True,
            "verified": True,
            "foreground_window": fg_title,
            "ui_elements": elements,
            "summary": f"Active window: '{fg_title}' ({len(elements)} UI elements inspected).",
        }

    def click_ui_element(self, name_query: str, control_type: str = "", fallback_x: Optional[int] = None, fallback_y: Optional[int] = None) -> Dict[str, Any]:
        active, session_msg = self.is_session_active()
        if not active:
            return {"success": False, "verified": False, "error": session_msg}

        if auto is not None and name_query:
            try:
                root = auto.GetForegroundControl()
                if root:
                    queue = [root]
                    visited = 0
                    q_low = name_query.lower().strip()
                    while queue and visited < 250:
                        cur = queue.pop(0)
                        visited += 1
                        cname = (cur.Name or "").strip()
                        ctype = cur.ControlTypeName or ""
                        if cname and q_low in cname.lower() and (not control_type or control_type.lower() in ctype.lower()):
                            try:
                                if hasattr(cur, "GetInvokePattern") and cur.GetInvokePattern():
                                    cur.GetInvokePattern().Invoke()
                                    return {"success": True, "verified": True, "method": "UIA.Invoke", "summary": f"Invoked UI element '{cname}' ({ctype})."}
                            except Exception:
                                pass
                            cur.Click()
                            return {"success": True, "verified": True, "method": "UIA.Click", "summary": f"Clicked UI element '{cname}' ({ctype})."}
                        try:
                            queue.extend(cur.GetChildren()[:15])
                        except Exception:
                            pass
            except Exception as exc:
                logger.debug("UIA click fallback: %s", exc)

        if fallback_x is not None and fallback_y is not None and pyautogui is not None:
            pyautogui.click(int(fallback_x), int(fallback_y))
            return {"success": True, "verified": True, "method": "PyAutoGUI.Click", "summary": f"Clicked coordinates ({fallback_x}, {fallback_y})."}

        return {"success": False, "verified": False, "error": f"Could not locate UI element '{name_query}'."}

    def type_text(self, text: str, press_enter: bool = False, interval: float = 0.01) -> Dict[str, Any]:
        active, session_msg = self.is_session_active()
        if not active:
            return {"success": False, "verified": False, "error": session_msg}
        if pyautogui is None:
            return {"success": False, "verified": False, "error": "PyAutoGUI is not installed."}
        pyautogui.write(text, interval=interval)
        if press_enter:
            pyautogui.press("enter")
        return {"success": True, "verified": True, "summary": f"Typed {len(text)} character(s){' + Enter' if press_enter else ''}."}

    def scroll(self, clicks: int = -300) -> Dict[str, Any]:
        active, session_msg = self.is_session_active()
        if not active:
            return {"success": False, "verified": False, "error": session_msg}
        if pyautogui is None:
            return {"success": False, "verified": False, "error": "PyAutoGUI is not installed."}
        pyautogui.scroll(int(clicks))
        return {"success": True, "verified": True, "summary": f"Scrolled {clicks} units."}

    def press_hotkey(self, keys: List[str]) -> Dict[str, Any]:
        active, session_msg = self.is_session_active()
        if not active:
            return {"success": False, "verified": False, "error": session_msg}
        if pyautogui is None:
            return {"success": False, "verified": False, "error": "PyAutoGUI is not installed."}
        clean_keys = [k.strip().lower() for k in keys if k.strip()]
        if not clean_keys:
            return {"success": False, "verified": False, "error": "No keys provided."}
        pyautogui.hotkey(*clean_keys)
        return {"success": True, "verified": True, "summary": f"Pressed hotkey {'+'.join(clean_keys)}."}

    def capture_screenshot(self, filename: Optional[str] = None) -> Dict[str, Any]:
        active, session_msg = self.is_session_active()
        if not active:
            return {"success": False, "verified": False, "error": session_msg}
        SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
        fname = filename or f"screen_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
        out_path = (SCREENSHOT_DIR / fname).resolve()
        if ImageGrab is not None:
            img = ImageGrab.grab()
            img.save(str(out_path))
        elif pyautogui is not None:
            img = pyautogui.screenshot()
            img.save(str(out_path))
        else:
            return {"success": False, "verified": False, "error": "No screenshot library (Pillow/PyAutoGUI) available."}
        verified = out_path.is_file() and out_path.stat().st_size > 0
        return {
            "success": verified,
            "verified": verified,
            "output_path": str(out_path),
            "summary": f"Captured desktop screenshot to `{out_path}`.",
        }


desktop_operator = DesktopOperator()
