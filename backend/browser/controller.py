"""
Module D — Playwright Browser Automation Controller for Mark 2.0.
Runs Playwright inside a dedicated single-thread actor so multi-threaded
HTTP handlers and background workers never hit greenlet cross-thread errors.
Supports persistent browser profiles, multi-tab management, navigation,
element interaction, form filling, uploads, downloads, extraction, and retries.
"""

from concurrent.futures import Future
import logging
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus
import uuid

try:
    from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError
except ImportError:
    sync_playwright = None
    PlaywrightTimeoutError = TimeoutError

from backend.desktop.operator import desktop_operator, KNOWN_FOLDERS

logger = logging.getLogger("Mark.Browser")

DEFAULT_PROFILE_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "browser_profile"
DEFAULT_DOWNLOAD_DIR = KNOWN_FOLDERS.get("downloads", Path.home() / "Downloads")


class BrowserController:
    """Thread-safe Playwright controller using a dedicated worker thread."""

    def __init__(self, profile_dir: Optional[Path] = None, headless: bool = False):
        self.profile_dir = (profile_dir or DEFAULT_PROFILE_DIR).resolve()
        self.headless = headless
        self._cmd_queue: "queue.Queue[tuple[Any, Future]]" = queue.Queue()
        self._worker_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._pw = None
        self._context = None
        self._pages: List[Any] = []
        self._active_idx: int = 0

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._worker_thread and self._worker_thread.is_alive():
                return
            self._worker_thread = threading.Thread(target=self._worker_loop, name="MarkPlaywrightActor", daemon=True)
            self._worker_thread.start()

    def _worker_loop(self) -> None:
        while True:
            fn, fut = self._cmd_queue.get()
            if fn is None:
                self._close_internal()
                fut.set_result(True)
                break
            try:
                res = fn()
                fut.set_result(res)
            except Exception as exc:
                fut.set_exception(exc)

    def _run_on_actor(self, fn: Any, timeout: float = 60.0) -> Any:
        if sync_playwright is None:
            return {"success": False, "verified": False, "error": "Playwright is not installed in .venv."}
        self._ensure_worker()
        fut: Future = Future()
        self._cmd_queue.put((fn, fut))
        try:
            return fut.result(timeout=timeout)
        except Exception as exc:
            return {"success": False, "verified": False, "error": f"{type(exc).__name__}: {exc}"}

    def _resolve_browser_launch(self, headless: Optional[bool] = None) -> Dict[str, Any]:
        use_headless = self.headless if headless is None else headless
        kwargs: Dict[str, Any] = {
            "headless": use_headless,
            "accept_downloads": True,
        }
        chrome_exe = desktop_operator.resolve_executable("chrome")
        edge_exe = desktop_operator.resolve_executable("edge")
        if chrome_exe and Path(chrome_exe).is_file():
            kwargs["executable_path"] = chrome_exe
        elif edge_exe and Path(edge_exe).is_file():
            kwargs["executable_path"] = edge_exe
        return kwargs

    def _ensure_context(self, headless: Optional[bool] = None) -> Any:
        if self._context is not None:
            try:
                _ = self._context.pages
                return self._context
            except Exception:
                self._close_internal()

        self.profile_dir.mkdir(parents=True, exist_ok=True)
        self._pw = sync_playwright().start()
        launch_kwargs = self._resolve_browser_launch(headless=headless)
        self._context = self._pw.chromium.launch_persistent_context(
            str(self.profile_dir),
            **launch_kwargs,
        )
        self._pages = list(self._context.pages)
        if not self._pages:
            self._pages = [self._context.new_page()]
        self._active_idx = 0
        return self._context

    def _get_active_page(self, headless: Optional[bool] = None) -> Any:
        ctx = self._ensure_context(headless=headless)
        self._pages = [p for p in ctx.pages if not p.is_closed()]
        if not self._pages:
            self._pages = [ctx.new_page()]
            self._active_idx = 0
        if self._active_idx >= len(self._pages):
            self._active_idx = len(self._pages) - 1
        return self._pages[self._active_idx]

    def _close_internal(self) -> None:
        try:
            if self._context is not None:
                for p in list(self._context.pages):
                    try:
                        p.close()
                    except Exception:
                        pass
                self._context.close()
        except Exception:
            pass
        try:
            if self._pw is not None:
                self._pw.stop()
        except Exception:
            pass
        self._context = None
        self._pw = None
        self._pages = []
        self._active_idx = 0

    def close(self) -> Dict[str, Any]:
        if not (self._worker_thread and self._worker_thread.is_alive()):
            return {"success": True, "verified": True, "summary": "Browser session already closed."}
        fut: Future = Future()
        self._cmd_queue.put((None, fut))
        try:
            fut.result(timeout=25.0)
        except Exception:
            self._context = None
            self._pw = None
        return {"success": True, "verified": True, "summary": "Closed browser automation session."}

    def navigate(self, url: str, new_tab: bool = False, headless: Optional[bool] = None, retries: int = 2) -> Dict[str, Any]:
        clean_url = (url or "").strip()
        if not clean_url.startswith(("http://", "https://", "file://")):
            clean_url = "https://" + clean_url

        def _op():
            ctx = self._ensure_context(headless=headless)
            if new_tab:
                page = ctx.new_page()
                self._pages = list(ctx.pages)
                self._active_idx = len(self._pages) - 1
            else:
                page = self._get_active_page(headless=headless)

            last_err = ""
            for attempt in range(retries + 1):
                try:
                    resp = page.goto(clean_url, wait_until="domcontentloaded", timeout=25000)
                    title = page.title()
                    cur_url = page.url
                    status = resp.status if resp else 200
                    return {
                        "success": True,
                        "verified": bool(cur_url),
                        "url": cur_url,
                        "title": title,
                        "http_status": status,
                        "tab_index": self._active_idx,
                        "summary": f"Navigated to `{cur_url}` (title: '{title}', status={status}).",
                    }
                except Exception as exc:
                    last_err = str(exc)
                    if attempt < retries:
                        time.sleep(0.8)
            return {"success": False, "verified": False, "error": f"Navigation failed after {retries + 1} attempts: {last_err}"}

        return self._run_on_actor(_op, timeout=60.0)

    def list_tabs(self) -> Dict[str, Any]:
        def _op():
            ctx = self._ensure_context()
            self._pages = [p for p in ctx.pages if not p.is_closed()]
            tabs = []
            for idx, p in enumerate(self._pages):
                tabs.append({"index": idx, "url": p.url, "title": p.title(), "active": idx == self._active_idx})
            return {"success": True, "verified": True, "tabs": tabs, "summary": f"{len(tabs)} open browser tab(s)."}
        return self._run_on_actor(_op)

    def switch_tab(self, index: int) -> Dict[str, Any]:
        def _op():
            ctx = self._ensure_context()
            self._pages = [p for p in ctx.pages if not p.is_closed()]
            if not (0 <= index < len(self._pages)):
                return {"success": False, "verified": False, "error": f"Tab index {index} out of range (0..{len(self._pages)-1})."}
            self._active_idx = index
            p = self._pages[index]
            p.bring_to_front()
            return {"success": True, "verified": True, "url": p.url, "title": p.title(), "summary": f"Switched to tab {index}: {p.title()}"}
        return self._run_on_actor(_op)

    def extract(self, url: Optional[str] = None, selector: str = "body", max_chars: int = 8000, headless: Optional[bool] = None) -> Dict[str, Any]:
        def _op():
            page = self._get_active_page(headless=headless)
            if url:
                clean = url.strip()
                if not clean.startswith(("http://", "https://", "file://")):
                    clean = "https://" + clean
                page.goto(clean, wait_until="domcontentloaded", timeout=25000)
            loc = page.locator(selector).first
            text = loc.inner_text(timeout=10000) if loc.count() > 0 else page.inner_text("body")
            links = page.eval_on_selector_all(
                "a[href]",
                "els => els.slice(0, 25).map(e => ({text: (e.innerText || '').trim().slice(0, 120), href: e.href}))",
            )
            clipped = (text or "").strip()[:max_chars]
            return {
                "success": True,
                "verified": bool(clipped) or bool(page.url),
                "url": page.url,
                "title": page.title(),
                "text": clipped,
                "links": links,
                "summary": f"Extracted {len(clipped)} chars and {len(links)} link(s) from `{page.url}`.",
            }
        return self._run_on_actor(_op, timeout=45.0)

    def web_search(self, query: str, headless: Optional[bool] = None) -> Dict[str, Any]:
        search_url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
        res = self.extract(url=search_url, selector="body", max_chars=6000, headless=headless)
        if res.get("success"):
            res["query"] = query
            res["summary"] = f"Searched web for '{query}' via browser ({len(res.get('links', []))} links found)."
        return res

    def click(self, selector: str, timeout_ms: int = 8000) -> Dict[str, Any]:
        def _op():
            page = self._get_active_page()
            page.locator(selector).first.click(timeout=timeout_ms)
            page.wait_for_load_state("domcontentloaded", timeout=10000)
            return {
                "success": True,
                "verified": True,
                "url": page.url,
                "title": page.title(),
                "summary": f"Clicked `{selector}` (now on `{page.url}`).",
            }
        return self._run_on_actor(_op)

    def fill_form(self, fields: Dict[str, str], submit_selector: Optional[str] = None) -> Dict[str, Any]:
        def _op():
            page = self._get_active_page()
            filled = []
            for sel, val in fields.items():
                page.locator(sel).first.fill(str(val), timeout=8000)
                filled.append(sel)
            if submit_selector:
                page.locator(submit_selector).first.click(timeout=8000)
                page.wait_for_load_state("domcontentloaded", timeout=12000)
            return {
                "success": True,
                "verified": len(filled) == len(fields),
                "filled_fields": filled,
                "submitted": bool(submit_selector),
                "url": page.url,
                "summary": f"Filled {len(filled)} form field(s){' and submitted' if submit_selector else ''}.",
            }
        return self._run_on_actor(_op)

    def upload_file(self, selector: str, file_path: str) -> Dict[str, Any]:
        fpath = Path(file_path).resolve()
        if not fpath.is_file():
            return {"success": False, "verified": False, "error": f"Upload file not found: {fpath}"}

        def _op():
            page = self._get_active_page()
            page.locator(selector).first.set_input_files(str(fpath), timeout=8000)
            return {"success": True, "verified": True, "file": str(fpath), "summary": f"Attached `{fpath.name}` to `{selector}`."}
        return self._run_on_actor(_op)

    def download(self, click_selector: Optional[str] = None, url: Optional[str] = None, dest_dir: Optional[str] = None) -> Dict[str, Any]:
        target_dir = Path(dest_dir).resolve() if dest_dir else DEFAULT_DOWNLOAD_DIR
        target_dir.mkdir(parents=True, exist_ok=True)

        def _op():
            page = self._get_active_page()
            if url and not click_selector:
                with page.expect_download(timeout=20000) as dl_info:
                    page.evaluate("u => { const a = document.createElement('a'); a.href = u; a.download = ''; document.body.appendChild(a); a.click(); a.remove(); }", url)
                dl = dl_info.value
            elif click_selector:
                with page.expect_download(timeout=20000) as dl_info:
                    page.locator(click_selector).first.click(timeout=8000)
                dl = dl_info.value
            else:
                return {"success": False, "verified": False, "error": "Provide click_selector or url for download."}

            suggested = dl.suggested_filename or f"download_{uuid.uuid4().hex[:8]}"
            save_path = target_dir / suggested
            dl.save_as(str(save_path))
            ok = save_path.is_file() and save_path.stat().st_size > 0
            return {
                "success": ok,
                "verified": ok,
                "output_path": str(save_path),
                "size_bytes": save_path.stat().st_size if ok else 0,
                "summary": f"Downloaded `{suggested}` to `{save_path}`.",
            }
        return self._run_on_actor(_op, timeout=45.0)

    def run_workflow(self, steps: List[Dict[str, Any]], headless: Optional[bool] = None) -> Dict[str, Any]:
        """Executes a multi-step browser workflow sequentially, reporting completed vs failed steps accurately."""
        results: List[Dict[str, Any]] = []
        for idx, step in enumerate(steps):
            action = str(step.get("action", "")).lower().strip()
            if action == "navigate":
                res = self.navigate(step["url"], new_tab=bool(step.get("new_tab", False)), headless=headless)
            elif action == "extract":
                res = self.extract(url=step.get("url"), selector=step.get("selector", "body"), headless=headless)
            elif action == "click":
                res = self.click(step["selector"])
            elif action == "fill_form":
                res = self.fill_form(step.get("fields", {}), submit_selector=step.get("submit_selector"))
            elif action == "download":
                res = self.download(click_selector=step.get("click_selector"), url=step.get("url"), dest_dir=step.get("dest_dir"))
            else:
                res = {"success": False, "verified": False, "error": f"Unknown browser workflow action '{action}'."}

            results.append({"step": idx + 1, "action": action, **res})
            if not res.get("success"):
                return {
                    "success": False,
                    "verified": False,
                    "completed_steps": idx,
                    "total_steps": len(steps),
                    "step_results": results,
                    "error": res.get("error", f"Step {idx + 1} ({action}) failed."),
                    "summary": f"Browser workflow stopped at step {idx + 1}/{len(steps)} ({action}): {res.get('error')}",
                }
        return {
            "success": True,
            "verified": True,
            "completed_steps": len(steps),
            "total_steps": len(steps),
            "step_results": results,
            "summary": f"Completed all {len(steps)} browser workflow step(s).",
        }


browser_controller = BrowserController()
