"""
Mark Reliable Output & Continuation Engine (MROCE) - Streaming Coordinator.
Coordinates Server-Sent Events (SSE), response lifecycle events, and client reconnection recovery.
Guarantees completion events are ONLY sent after full assembly, completeness, and assurance checks pass.
"""

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import json
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("Mark.MROCE.Streaming")


class StreamLifecycleStage(str, Enum):
    GENERATING = "GENERATING"
    STREAMING = "STREAMING"
    CONTINUING = "CONTINUING"
    VERIFYING = "VERIFYING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass
class CachedStreamResponse:
    """Cached response record for client reconnection recovery."""
    response_id: str
    turn_id: int
    user_prompt: str
    current_text: str = ""
    stage: StreamLifecycleStage = StreamLifecycleStage.GENERATING
    tokens_streamed: int = 0
    continuation_count: int = 0
    verification_data: Optional[Dict[str, Any]] = None
    msie_data: Optional[Dict[str, Any]] = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    is_complete: bool = False
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "response_id": self.response_id,
            "turn_id": self.turn_id,
            "stage": self.stage.value,
            "reply": self.current_text,
            "is_complete": self.is_complete,
            "continuation_count": self.continuation_count,
            "verification": self.verification_data,
            "msie": self.msie_data,
            "error": self.error,
            "updated_at": self.updated_at,
        }


class StreamCoordinator:
    """
    Manages active streaming turns and recovery buffers.
    Ensures safe reconnection handling and consistent event sequencing.
    """

    def __init__(self, max_cache_size: int = 50, ttl_seconds: float = 3600.0):
        self._cache: Dict[str, CachedStreamResponse] = {}
        self._turn_index: Dict[int, str] = {}
        self._lock = threading.Lock()
        self._max_cache_size = max_cache_size
        self._ttl_seconds = ttl_seconds

    def register_turn(self, response_id: str, turn_id: int, user_prompt: str) -> CachedStreamResponse:
        """Initializes tracking for a new generation turn."""
        with self._lock:
            self._cleanup_expired()
            record = CachedStreamResponse(
                response_id=response_id,
                turn_id=turn_id,
                user_prompt=user_prompt,
                stage=StreamLifecycleStage.GENERATING,
            )
            self._cache[response_id] = record
            self._turn_index[turn_id] = response_id
            return record

    def update_text(self, response_id: str, token_chunk: str):
        """Appends streaming token chunk to cached turn."""
        with self._lock:
            rec = self._cache.get(response_id)
            if rec:
                rec.current_text += token_chunk
                rec.tokens_streamed += 1
                rec.stage = StreamLifecycleStage.STREAMING
                rec.updated_at = time.time()

    def update_stage(
        self,
        response_id: str,
        stage: StreamLifecycleStage,
        error: Optional[str] = None,
        continuation_count: Optional[int] = None,
    ):
        """Updates the active lifecycle stage for this response."""
        with self._lock:
            rec = self._cache.get(response_id)
            if rec:
                rec.stage = stage
                rec.updated_at = time.time()
                if error:
                    rec.error = error
                if continuation_count is not None:
                    rec.continuation_count = continuation_count

    def mark_completed(
        self,
        response_id: str,
        final_text: str,
        verification_data: Optional[Dict[str, Any]] = None,
        msie_data: Optional[Dict[str, Any]] = None,
    ):
        """Marks turn as fully verified and delivered."""
        with self._lock:
            rec = self._cache.get(response_id)
            if rec:
                rec.current_text = final_text
                rec.verification_data = verification_data
                rec.msie_data = msie_data
                rec.stage = StreamLifecycleStage.COMPLETED
                rec.is_complete = True
                rec.updated_at = time.time()

    def get_by_response_id(self, response_id: str) -> Optional[CachedStreamResponse]:
        """Retrieves cached response for client reconnection."""
        with self._lock:
            return self._cache.get(response_id)

    def get_by_turn_id(self, turn_id: int) -> Optional[CachedStreamResponse]:
        """Retrieves cached response by turn integer ID."""
        with self._lock:
            resp_id = self._turn_index.get(turn_id)
            if resp_id:
                return self._cache.get(resp_id)
            return None

    def _cleanup_expired(self):
        """Evicts expired records or maintains max cache limit."""
        now = time.time()
        expired_keys = [
            k for k, v in self._cache.items()
            if (now - v.created_at) > self._ttl_seconds
        ]
        for k in expired_keys:
            rec = self._cache.pop(k, None)
            if rec and rec.turn_id in self._turn_index:
                self._turn_index.pop(rec.turn_id, None)

        if len(self._cache) > self._max_cache_size:
            # Pop oldest
            oldest_k = min(self._cache.keys(), key=lambda k: self._cache[k].created_at)
            rec = self._cache.pop(oldest_k, None)
            if rec and rec.turn_id in self._turn_index:
                self._turn_index.pop(rec.turn_id, None)


stream_coordinator = StreamCoordinator()
