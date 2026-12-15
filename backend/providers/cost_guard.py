"""
Strict Zero-Additional-Cost Policy Guard (Phase 12).
Enforces provider cost classification, free-tier quota monitoring, rate limits,
circuit breakers, and automatic stopping on quota exhaustion.
"""

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import logging
import os
import threading
import time
from typing import Any, Deque, Dict, Optional, Tuple

from backend.persistence.database import mark_db

logger = logging.getLogger("Mark.CostGuard")


class CostTier(str, Enum):
    FREE_LOCAL = "free_local"
    FREE_TIER_API = "free_tier_api"
    PAID_BLOCKED = "paid_blocked"


@dataclass
class ProviderLimits:
    cost_tier: CostTier
    free_only_required: bool = True
    max_requests_per_minute: int = 15
    max_requests_per_day: int = 250
    max_tokens_per_minute: int = 10000
    max_tokens_per_day: int = 150000
    cooldown_on_429_sec: float = 60.0


@dataclass
class ProviderQuotaStatus:
    provider: str
    cost_tier: str
    available: bool
    reason: str
    requests_today: int = 0
    tokens_today: int = 0
    requests_last_minute: int = 0
    quota_errors: int = 0
    circuit_open_remaining_sec: float = 0.0


class ProviderCostGuard:
    """
    Thread-safe zero-expenditure guard across all local and external providers.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._limits: Dict[str, ProviderLimits] = {
            "ollama": ProviderLimits(
                cost_tier=CostTier.FREE_LOCAL,
                free_only_required=False,
                max_requests_per_minute=1000,
                max_requests_per_day=100000,
                max_tokens_per_minute=1000000,
                max_tokens_per_day=100000000,
            ),
            "gemini": ProviderLimits(
                cost_tier=CostTier.FREE_TIER_API,
                free_only_required=True,
                max_requests_per_minute=int(os.environ.get("GEMINI_MAX_RPM", "12")),
                max_requests_per_day=int(os.environ.get("GEMINI_MAX_RPD", "250")),
                max_tokens_per_minute=int(os.environ.get("GEMINI_MAX_TPM", "25000")),
                max_tokens_per_day=int(os.environ.get("GEMINI_MAX_TPD", "250000")),
            ),
            "groq": ProviderLimits(
                cost_tier=CostTier.FREE_TIER_API,
                free_only_required=True,
                max_requests_per_minute=int(os.environ.get("MAX_REQUESTS_PER_MINUTE", "20")),
                max_requests_per_day=int(os.environ.get("MAX_REQUESTS_PER_DAY", "500")),
                max_tokens_per_minute=int(os.environ.get("MAX_TOKENS_PER_MINUTE", "5000")),
                max_tokens_per_day=int(os.environ.get("MAX_TOKENS_PER_DAY", "100000")),
            ),
            "xai": ProviderLimits(
                cost_tier=CostTier.FREE_TIER_API,
                free_only_required=True,
                max_requests_per_minute=int(os.environ.get("XAI_MAX_RPM", "10")),
                max_requests_per_day=int(os.environ.get("XAI_MAX_RPD", "100")),
                max_tokens_per_minute=int(os.environ.get("XAI_MAX_TPM", "10000")),
                max_tokens_per_day=int(os.environ.get("XAI_MAX_TPD", "100000")),
            ),
        }
        self._minute_windows: Dict[str, Deque[Tuple[float, int]]] = {
            k: deque() for k in self._limits
        }
        self._circuit_until: Dict[str, float] = {}
        self._circuit_reason: Dict[str, str] = {}
        self._daily_cache: Dict[str, Dict[str, int]] = {}
        self._date_utc = self._utc_day()
        self._load_today_from_db()

    @staticmethod
    def _utc_day() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _load_today_from_db(self) -> None:
        today = self._utc_day()
        self._date_utc = today
        try:
            with mark_db.connection() as conn:
                rows = conn.execute(
                    "SELECT provider, requests_count, tokens_count, quota_errors FROM provider_usage WHERE date_utc = ?",
                    (today,),
                ).fetchall()
                for r in rows:
                    self._daily_cache[r["provider"]] = {
                        "requests": int(r["requests_count"]),
                        "tokens": int(r["tokens_count"]),
                        "quota_errors": int(r["quota_errors"]),
                    }
        except Exception:
            pass

    def _roll_day_if_needed(self) -> None:
        today = self._utc_day()
        if today != self._date_utc:
            self._date_utc = today
            self._daily_cache.clear()
            self._load_today_from_db()

    def _prune_minute(self, provider: str, now: float) -> None:
        win = self._minute_windows.setdefault(provider, deque())
        cutoff = now - 60.0
        while win and win[0][0] < cutoff:
            win.popleft()

    def is_free_tier_allowed(self, provider: str) -> Tuple[bool, str]:
        """Checks environment config and strict free-only flag for a provider."""
        prov = provider.lower().strip()
        if prov == "ollama":
            return True, "local_free"

        if prov == "gemini":
            key = os.environ.get("GEMINI_API_KEY", "").strip()
            if not key:
                return False, "GEMINI_API_KEY not configured"
            if os.environ.get("GEMINI_FREE_ONLY", "true").lower() not in ("1", "true", "yes"):
                return False, "GEMINI_FREE_ONLY must be true under strict zero-cost policy"
            if os.environ.get("GEMINI_PAID_ALLOWED", "false").lower() in ("1", "true", "yes"):
                return False, "Paid Gemini tier is strictly forbidden"
            return True, "free_tier_configured"

        if prov == "groq":
            key = os.environ.get("GROQ_API_KEY", "").strip()
            if not key:
                return False, "GROQ_API_KEY not configured"
            if os.environ.get("GROQ_FREE_ONLY", "true").lower() not in ("1", "true", "yes"):
                return False, "GROQ_FREE_ONLY must be true under strict zero-cost policy"
            return True, "free_tier_configured"

        if prov == "xai":
            key = os.environ.get("XAI_API_KEY", "").strip()
            if not key:
                return False, "XAI_API_KEY not configured"
            # xAI has no automatic free tier unless explicitly verified & flagged free-only
            if os.environ.get("XAI_FREE_TIER_VERIFIED", "false").lower() not in ("1", "true", "yes"):
                return False, "xAI free-tier not explicitly verified; blocked by zero-cost policy"
            return True, "free_tier_configured"

        return False, f"Unknown provider '{provider}' blocked by zero-cost policy"

    def can_use(self, provider: str, estimated_tokens: int = 800) -> Tuple[bool, str]:
        prov = provider.lower().strip()
        allowed_cfg, cfg_reason = self.is_free_tier_allowed(prov)
        if not allowed_cfg:
            return False, cfg_reason

        limits = self._limits.get(prov)
        if not limits or limits.cost_tier == CostTier.PAID_BLOCKED:
            return False, f"Provider '{prov}' is not permitted under zero-cost policy"

        with self._lock:
            self._roll_day_if_needed()
            now = time.time()
            self._prune_minute(prov, now)

            if now < self._circuit_until.get(prov, 0.0):
                rem = round(self._circuit_until[prov] - now, 1)
                return False, f"Circuit breaker open for {prov} ({rem}s remaining: {self._circuit_reason.get(prov, '')})"

            daily = self._daily_cache.get(prov, {"requests": 0, "tokens": 0, "quota_errors": 0})
            if daily["requests"] >= limits.max_requests_per_day:
                return False, f"Daily request cap reached for {prov} ({daily['requests']}/{limits.max_requests_per_day})"
            if daily["tokens"] + estimated_tokens > limits.max_tokens_per_day:
                return False, f"Daily token cap reached for {prov} ({daily['tokens']}/{limits.max_tokens_per_day})"

            win = self._minute_windows[prov]
            if len(win) >= limits.max_requests_per_minute:
                return False, f"Per-minute request cap reached for {prov} ({len(win)}/{limits.max_requests_per_minute})"
            tok_min = sum(x[1] for x in win)
            if tok_min + estimated_tokens > limits.max_tokens_per_minute:
                return False, f"Per-minute token cap reached for {prov} ({tok_min}/{limits.max_tokens_per_minute})"

            return True, "OK"

    def record_usage(self, provider: str, total_tokens: int) -> None:
        prov = provider.lower().strip()
        with self._lock:
            self._roll_day_if_needed()
            now = time.time()
            tok = max(0, int(total_tokens))
            self._minute_windows.setdefault(prov, deque()).append((now, tok))
            daily = self._daily_cache.setdefault(prov, {"requests": 0, "tokens": 0, "quota_errors": 0})
            daily["requests"] += 1
            daily["tokens"] += tok
            self._persist_provider(prov, daily)

    def record_quota_error(self, provider: str, status_code: Optional[int], message: str) -> None:
        prov = provider.lower().strip()
        with self._lock:
            self._roll_day_if_needed()
            limits = self._limits.get(prov)
            cooldown = limits.cooldown_on_429_sec if limits else 60.0
            if status_code in (401, 403):
                cooldown = 3600.0
            elif status_code == 429 or "quota" in message.lower() or "resource_exhausted" in message.lower():
                cooldown = max(cooldown, 120.0)
            self._circuit_until[prov] = time.time() + cooldown
            self._circuit_reason[prov] = f"HTTP {status_code}: {message[:120]}"
            daily = self._daily_cache.setdefault(prov, {"requests": 0, "tokens": 0, "quota_errors": 0})
            daily["quota_errors"] += 1
            self._persist_provider(prov, daily)
            logger.warning(f"[CostGuard] Tripped circuit breaker for {prov}: {self._circuit_reason[prov]}")

    def _persist_provider(self, prov: str, daily: Dict[str, int]) -> None:
        try:
            with mark_db.connection() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO provider_usage
                    (provider, date_utc, requests_count, tokens_count, quota_errors, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (prov, self._date_utc, daily["requests"], daily["tokens"], daily["quota_errors"], time.time()),
                )
        except Exception:
            pass

    def get_status(self, provider: str) -> ProviderQuotaStatus:
        prov = provider.lower().strip()
        allowed, reason = self.can_use(prov, estimated_tokens=0)
        with self._lock:
            self._roll_day_if_needed()
            self._prune_minute(prov, time.time())
            daily = self._daily_cache.get(prov, {"requests": 0, "tokens": 0, "quota_errors": 0})
            limits = self._limits.get(prov)
            cd = max(0.0, self._circuit_until.get(prov, 0.0) - time.time())
            return ProviderQuotaStatus(
                provider=prov,
                cost_tier=limits.cost_tier.value if limits else CostTier.PAID_BLOCKED.value,
                available=allowed,
                reason=reason,
                requests_today=daily["requests"],
                tokens_today=daily["tokens"],
                requests_last_minute=len(self._minute_windows.get(prov, ())),
                quota_errors=daily["quota_errors"],
                circuit_open_remaining_sec=round(cd, 1),
            )

    def get_all_statuses(self) -> Dict[str, Any]:
        return {p: self.get_status(p).__dict__ for p in self._limits}


cost_guard = ProviderCostGuard()
