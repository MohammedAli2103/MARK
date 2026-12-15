"""
Security-Hardened Web Browser Subsystem (Phase 2.3).
Implements:
- SSRF protection (DNS resolution & private/loopback/link-local/reserved IP blocking)
- Redirect validation on every hop
- Download size caps & strict timeouts
- HTTPX async retrieval, optional Playwright JS rendering, optional Jina Reader fallback
- Auth/paywall respect (never bypasses authentication or paywalls)
"""

import asyncio
from dataclasses import dataclass
import ipaddress
import os
import socket
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import httpx

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 (Mark-Research/3.0)"
)
MAX_DOWNLOAD_BYTES = 2 * 1024 * 1024  # 2 MB cap per page
MAX_REDIRECTS = 4
DEFAULT_TIMEOUT = 8.0


@dataclass
class BrowserFetchResult:
    url: str
    final_url: str
    status_code: int
    content_type: str
    raw_html: str
    success: bool
    method: str = "httpx"
    access_restricted: bool = False
    error: str = ""


def validate_public_url(url: str) -> Tuple[bool, str]:
    """
    Validates scheme, hostname, and resolves IP addresses to reject private,
    loopback, link-local, multicast, or reserved networks (SSRF defense).
    """
    if not url or not isinstance(url, str):
        return False, "Empty URL"
    try:
        parsed = urlparse(url.strip())
    except Exception as exc:
        return False, f"Malformed URL: {exc}"

    if parsed.scheme not in ("http", "https"):
        return False, f"Disallowed scheme: {parsed.scheme}"

    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "Missing hostname"

    blocked_hosts = {"localhost", "127.0.0.1", "0.0.0.0", "::1", "metadata.google.internal"}
    if host in blocked_hosts or host.endswith(".local") or host.endswith(".internal"):
        return False, f"Blocked local/internal hostname: {host}"

    # If literal IP, validate directly
    try:
        ip_obj = ipaddress.ip_address(host)
        if not ip_obj.is_global or ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_reserved:
            return False, f"Blocked non-public IP address: {host}"
        return True, "ok"
    except ValueError:
        pass

    # DNS resolution check
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
        if not infos:
            return False, f"DNS resolution returned no addresses for {host}"
        for info in infos:
            ip_str = info[4][0]
            ip_obj = ipaddress.ip_address(ip_str)
            if (
                ip_obj.is_private
                or ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_multicast
                or ip_obj.is_reserved
                or ip_obj.is_unspecified
            ):
                return False, f"SSRF protection blocked resolved non-public IP {ip_str} for {host}"
        return True, "ok"
    except socket.gaierror as exc:
        return False, f"DNS resolution failed for {host}: {exc}"
    except Exception as exc:
        return False, f"URL validation error: {exc}"


class SecureWebBrowser:
    """Async browser with SSRF checks, redirect validation, and optional JS/Jina fallbacks."""

    def __init__(
        self,
        timeout: float = DEFAULT_TIMEOUT,
        max_bytes: int = MAX_DOWNLOAD_BYTES,
        enable_jina_fallback: Optional[bool] = None,
    ):
        self.timeout = timeout
        self.max_bytes = max_bytes
        if enable_jina_fallback is None:
            self.enable_jina_fallback = os.environ.get("ENABLE_JINA_READER_FALLBACK", "false").lower() in ("1", "true", "yes")
        else:
            self.enable_jina_fallback = enable_jina_fallback

    async def fetch(self, url: str, allow_js_render: bool = True) -> BrowserFetchResult:
        loop = asyncio.get_running_loop()
        ok, reason = await loop.run_in_executor(None, validate_public_url, url)
        if not ok:
            return BrowserFetchResult(
                url=url,
                final_url=url,
                status_code=0,
                content_type="",
                raw_html="",
                success=False,
                error=reason,
            )

        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.5",
            "Accept-Language": "en-US,en;q=0.9",
        }
        if "wikipedia.org" in url.lower():
            headers["User-Agent"] = "MarkAssistant/3.0 (https://github.com/MohammedAli2103/Mark)"

        current_url = url
        try:
            async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=False, headers=headers) as client:
                for _ in range(MAX_REDIRECTS + 1):
                    resp = await client.get(current_url)
                    if resp.status_code in (301, 302, 303, 307, 308):
                        loc = resp.headers.get("location", "")
                        if not loc:
                            break
                        next_url = urljoin(current_url, loc)
                        redir_ok, redir_reason = await loop.run_in_executor(None, validate_public_url, next_url)
                        if not redir_ok:
                            return BrowserFetchResult(
                                url=url,
                                final_url=next_url,
                                status_code=resp.status_code,
                                content_type="",
                                raw_html="",
                                success=False,
                                error=f"Redirect blocked by SSRF policy: {redir_reason}",
                            )
                        current_url = next_url
                        continue

                    if resp.status_code in (401, 402, 403, 451):
                        return BrowserFetchResult(
                            url=url,
                            final_url=current_url,
                            status_code=resp.status_code,
                            content_type=resp.headers.get("content-type", ""),
                            raw_html="",
                            success=False,
                            access_restricted=True,
                            error=f"Access restricted (HTTP {resp.status_code}); paywall/auth never bypassed.",
                        )

                    if resp.status_code >= 400:
                        return BrowserFetchResult(
                            url=url,
                            final_url=current_url,
                            status_code=resp.status_code,
                            content_type=resp.headers.get("content-type", ""),
                            raw_html="",
                            success=False,
                            error=f"HTTP {resp.status_code}",
                        )

                    raw_bytes = resp.content[:self.max_bytes]
                    ctype = resp.headers.get("content-type", "").lower()
                    raw_text = raw_bytes.decode(resp.encoding or "utf-8", errors="replace")

                    # Check for JS-heavy shell with very little visible content
                    if allow_js_render and self._looks_js_rendered(raw_text):
                        js_res = await self._try_playwright(current_url)
                        if js_res and js_res.success:
                            return js_res
                        if self.enable_jina_fallback:
                            jina_res = await self._try_jina_reader(current_url)
                            if jina_res and jina_res.success:
                                return jina_res

                    return BrowserFetchResult(
                        url=url,
                        final_url=current_url,
                        status_code=resp.status_code,
                        content_type=ctype,
                        raw_html=raw_text,
                        success=True,
                        method="httpx",
                    )

                return BrowserFetchResult(
                    url=url,
                    final_url=current_url,
                    status_code=0,
                    content_type="",
                    raw_html="",
                    success=False,
                    error="Too many redirects",
                )
        except Exception as exc:
            return BrowserFetchResult(
                url=url,
                final_url=current_url,
                status_code=0,
                content_type="",
                raw_html="",
                success=False,
                error=str(exc),
            )

    @staticmethod
    def _looks_js_rendered(html: str) -> bool:
        low = html.lower()
        if "enable javascript" in low and len(html) < 12000:
            return True
        if ('id="root"' in low or 'id="__next"' in low) and low.count("<p") < 2 and len(html) < 8000:
            return True
        return False

    async def _try_playwright(self, url: str) -> Optional[BrowserFetchResult]:
        try:
            from playwright.async_api import async_playwright
        except ImportError:
            return None
        try:
            async with async_playwright() as pw:
                browser = await pw.chromium.launch(headless=True)
                try:
                    page = await browser.new_page(user_agent=USER_AGENT)
                    await page.goto(url, wait_until="domcontentloaded", timeout=int(self.timeout * 1000))
                    html = await page.content()
                    return BrowserFetchResult(
                        url=url,
                        final_url=page.url,
                        status_code=200,
                        content_type="text/html",
                        raw_html=html[:self.max_bytes],
                        success=bool(html.strip()),
                        method="playwright",
                    )
                finally:
                    await browser.close()
        except Exception:
            return None

    async def _try_jina_reader(self, url: str) -> Optional[BrowserFetchResult]:
        """Optional Jina Reader fallback for public pages (free endpoint, strictly opt-in)."""
        try:
            jina_url = f"https://r.jina.ai/{url}"
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.get(jina_url, headers={"User-Agent": USER_AGENT})
                if resp.status_code == 200 and len(resp.text.strip()) > 100:
                    return BrowserFetchResult(
                        url=url,
                        final_url=url,
                        status_code=200,
                        content_type="text/plain",
                        raw_html=resp.text[:self.max_bytes],
                        success=True,
                        method="jina_reader",
                    )
        except Exception:
            pass
        return None

    async def fetch_many(self, urls: List[str], max_concurrency: int = 4) -> List[BrowserFetchResult]:
        sem = asyncio.Semaphore(max_concurrency)

        async def _one(u: str) -> BrowserFetchResult:
            async with sem:
                return await self.fetch(u)

        return await asyncio.gather(*[_one(u) for u in urls])


secure_browser = SecureWebBrowser()
