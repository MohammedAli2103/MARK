"""
Mark Self-Improvement Engine (MSIE) — Groq Free-Tier Usage Manager.

Enforces zero-expenditure policy:
- 20 requests per minute ceiling.
- 500 requests per day ceiling.
- 5,000 tokens per minute ceiling.
- 100,000 tokens per day ceiling.
- Persistent daily counters stored in data/quality_memory/groq_usage.json.
- Thread-safe token bucket and sliding window.
- Circuit breaker on HTTP 429 or repeated errors.
"""

from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from typing import Dict, Any, Tuple, Optional

from backend.msie.config import msie_config


class GroqUsageManager:
    """Manages Groq API usage strictly within free-tier limits to prevent any financial expenditure."""

    def __init__(self, config=None):
        self.config = config or msie_config
        self._lock = threading.Lock()

        # Sliding window for minute tracking: stores (timestamp, token_count)
        self._minute_window: deque = deque()

        # Daily usage metrics
        self._current_date: str = self._get_utc_date_str()
        self._requests_today: int = 0
        self._tokens_today: int = 0
        self._prompt_tokens_today: int = 0
        self._completion_tokens_today: int = 0

        # Circuit breaker state
        self._consecutive_errors: int = 0
        self._circuit_open_until: float = 0.0
        self._last_circuit_reason: str = ""

        # Persistence path
        self._usage_file: Path = self.config.get_effective_memory_dir() / "groq_usage.json"
        self._load_persisted_usage()

    @staticmethod
    def _get_utc_date_str() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _cleanup_minute_window(self, now: float) -> None:
        """Removes entries older than 60 seconds from the sliding window."""
        cutoff = now - 60.0
        while self._minute_window and self._minute_window[0][0] < cutoff:
            self._minute_window.popleft()

    def _check_and_reset_daily(self) -> None:
        """Resets counters if a new UTC calendar day has begun."""
        today = self._get_utc_date_str()
        if today != self._current_date:
            self._current_date = today
            self._requests_today = 0
            self._tokens_today = 0
            self._prompt_tokens_today = 0
            self._completion_tokens_today = 0
            self._consecutive_errors = 0
            self._save_persisted_usage()

    def can_make_request(
        self,
        estimated_tokens: int = 500,
        is_optional: bool = False,
        wait_if_needed: bool = False,
        max_wait_sec: float = 30.0,
    ) -> Tuple[bool, str]:
        """
        Checks whether a request can be safely made without exceeding free-tier limits.
        Enforces 80-85% stop threshold on optional evaluations to reserve budget.
        Returns: (allowed: bool, reason: str)
        """
        start_wait = time.time()
        while True:
            with self._lock:
                now = time.time()
                self._check_and_reset_daily()
                self._cleanup_minute_window(now)

                # 1. Circuit breaker check
                if now < self._circuit_open_until:
                    remaining_cd = int(self._circuit_open_until - now)
                    return False, f"Circuit breaker active ({remaining_cd}s cooldown remaining; reason: {self._last_circuit_reason})"

                # 2. Daily request budget check
                if self._requests_today >= self.config.MAX_REQUESTS_PER_DAY:
                    return False, f"Daily request limit reached ({self._requests_today}/{self.config.MAX_REQUESTS_PER_DAY})"

                # 3. Daily token budget stop threshold for optional evaluations (80-85% rule)
                stop_limit = int(self.config.MAX_TOKENS_PER_DAY * self.config.DAILY_TOKEN_STOP_PERCENT)
                if is_optional and (self._tokens_today + estimated_tokens) > stop_limit:
                    return False, f"Optional evaluation stopped by {self.config.DAILY_TOKEN_STOP_PERCENT*100:.0f}% daily budget threshold ({self._tokens_today}/{stop_limit} tokens used; preserving {self.config.RESERVED_TOKEN_BUFFER} tokens)"

                # 4. Hard Daily token budget check (100% ceiling)
                if (self._tokens_today + estimated_tokens) > self.config.MAX_TOKENS_PER_DAY:
                    return False, f"Daily token budget reached ({self._tokens_today}/{self.config.MAX_TOKENS_PER_DAY})"

                # 5. Minute request rate check
                if len(self._minute_window) >= self.config.MAX_REQUESTS_PER_MINUTE:
                    if wait_if_needed and (time.time() - start_wait) < max_wait_sec:
                        sleep_time = max(0.5, self._minute_window[0][0] + 60.1 - now)
                    else:
                        return False, f"Per-minute request rate limit reached ({len(self._minute_window)}/min)"
                else:
                    sleep_time = 0.0

                # 6. Minute token rate check
                tokens_in_window = sum(item[1] for item in self._minute_window)
                if (tokens_in_window + estimated_tokens) > self.config.MAX_TOKENS_PER_MINUTE:
                    if wait_if_needed and (time.time() - start_wait) < max_wait_sec:
                        sleep_time = max(sleep_time, self._minute_window[0][0] + 60.1 - now)
                    else:
                        return False, f"Per-minute token rate limit reached ({tokens_in_window}/min)"

                if sleep_time <= 0.0:
                    return True, "OK"

            # Sleep outside lock to allow window to slide
            time.sleep(min(sleep_time, 2.0))
            if (time.time() - start_wait) >= max_wait_sec:
                return False, f"Minute sliding window wait timeout ({max_wait_sec}s exceeded)"

    def record_success(self, prompt_tokens: int, completion_tokens: int) -> None:
        """Records successful API request and consumed tokens."""
        with self._lock:
            now = time.time()
            self._check_and_reset_daily()

            total_tokens = max(0, prompt_tokens + completion_tokens)
            self._minute_window.append((now, total_tokens))

            self._requests_today += 1
            self._tokens_today += total_tokens
            self._prompt_tokens_today += prompt_tokens
            self._completion_tokens_today += completion_tokens
            self._consecutive_errors = 0  # Reset consecutive error counter on success

            self._save_persisted_usage()

    def record_error(self, status_code: Optional[int] = None, error_message: str = "", headers: Optional[Dict[str, str]] = None) -> None:
        """Records API error and updates circuit breaker if appropriate."""
        with self._lock:
            now = time.time()
            self._consecutive_errors += 1
            reason = f"HTTP {status_code}: {error_message}" if status_code else error_message

            # Rate limit 429 check
            if status_code == 429 or "rate limit" in error_message.lower():
                retry_after = 60.0
                if headers and "retry-after" in headers:
                    try:
                        retry_after = float(headers["retry-after"])
                    except ValueError:
                        pass
                cooldown = max(self.config.CIRCUIT_BREAKER_COOLDOWN_SEC, retry_after)
                self._circuit_open_until = now + cooldown
                self._last_circuit_reason = f"Rate limit 429 encountered ({reason})"
                return

            # Check consecutive errors
            if self._consecutive_errors >= self.config.CONSECUTIVE_ERRORS_THRESHOLD:
                self._circuit_open_until = now + self.config.CIRCUIT_BREAKER_COOLDOWN_SEC
                self._last_circuit_reason = f"Too many consecutive failures ({self._consecutive_errors} errors: {reason})"

    def inspect_rate_limit_headers(self, headers: Dict[str, str]) -> None:
        """Parses Groq rate limit headers and throttles if upstream quota is near zero."""
        with self._lock:
            now = time.time()
            # Standard Groq headers: x-ratelimit-remaining-requests, x-ratelimit-remaining-tokens
            rem_req = headers.get("x-ratelimit-remaining-requests") or headers.get("x-ratelimit-remaining-requests-minute")
            rem_tok = headers.get("x-ratelimit-remaining-tokens") or headers.get("x-ratelimit-remaining-tokens-minute")

            if rem_req is not None:
                try:
                    if int(rem_req) <= 1:
                        self._circuit_open_until = max(self._circuit_open_until, now + 10.0)
                        self._last_circuit_reason = "Upstream request quota nearly exhausted"
                except ValueError:
                    pass

            if rem_tok is not None:
                try:
                    if int(rem_tok) <= 200:
                        self._circuit_open_until = max(self._circuit_open_until, now + 10.0)
                        self._last_circuit_reason = "Upstream token quota nearly exhausted"
                except ValueError:
                    pass

    def get_usage_metrics(self) -> Dict[str, Any]:
        """Returns snapshot of current usage, remaining limits, and circuit status."""
        with self._lock:
            now = time.time()
            self._cleanup_minute_window(now)
            tokens_in_window = sum(item[1] for item in self._minute_window)

            circuit_active = now < self._circuit_open_until
            circuit_cd = max(0, int(self._circuit_open_until - now)) if circuit_active else 0

            return {
                "date": self._current_date,
                "requests_today": self._requests_today,
                "max_requests_day": self.config.MAX_REQUESTS_PER_DAY,
                "requests_remaining_day": max(0, self.config.MAX_REQUESTS_PER_DAY - self._requests_today),
                "tokens_today": self._tokens_today,
                "max_tokens_day": self.config.MAX_TOKENS_PER_DAY,
                "tokens_remaining_day": max(0, self.config.MAX_TOKENS_PER_DAY - self._tokens_today),
                "prompt_tokens_today": self._prompt_tokens_today,
                "completion_tokens_today": self._completion_tokens_today,
                "requests_last_minute": len(self._minute_window),
                "max_requests_minute": self.config.MAX_REQUESTS_PER_MINUTE,
                "tokens_last_minute": tokens_in_window,
                "max_tokens_minute": self.config.MAX_TOKENS_PER_MINUTE,
                "circuit_breaker_active": circuit_active,
                "circuit_cooldown_remaining_sec": circuit_cd,
                "last_circuit_reason": self._last_circuit_reason,
            }

    def reset_usage_for_testing(self) -> None:
        """Utility for test suites to clear limits and circuit breakers."""
        with self._lock:
            self._minute_window.clear()
            self._requests_today = 0
            self._tokens_today = 0
            self._prompt_tokens_today = 0
            self._completion_tokens_today = 0
            self._consecutive_errors = 0
            self._circuit_open_until = 0.0
            self._last_circuit_reason = ""
            self._save_persisted_usage()

    def _save_persisted_usage(self) -> None:
        """Saves daily usage metrics to disk."""
        data = {
            "date": self._current_date,
            "requests_today": self._requests_today,
            "tokens_today": self._tokens_today,
            "prompt_tokens_today": self._prompt_tokens_today,
            "completion_tokens_today": self._completion_tokens_today,
        }
        try:
            self._usage_file.parent.mkdir(parents=True, exist_ok=True)
            import os
            tmp_file = self._usage_file.with_suffix(".tmp")
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp_file, self._usage_file)
        except Exception:
            pass

    def _load_persisted_usage(self) -> None:
        """Loads daily usage metrics from disk if existing."""
        if not self._usage_file.is_file():
            return
        try:
            with open(self._usage_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                if data.get("date") == self._current_date:
                    self._requests_today = int(data.get("requests_today", 0))
                    self._tokens_today = int(data.get("tokens_today", 0))
                    self._prompt_tokens_today = int(data.get("prompt_tokens_today", 0))
                    self._completion_tokens_today = int(data.get("completion_tokens_today", 0))
        except Exception:
            pass


# Singleton instance
usage_manager = GroqUsageManager()
