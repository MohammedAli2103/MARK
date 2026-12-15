"""
Profiling utilities, stage timers, and GPU-aware task execution gate for Mark.
Prevents multiple concurrent LLM calls from thrashing 6 GB VRAM on the laptop GPU,
and provides lightweight sub-millisecond execution profilers.
"""

import asyncio
from contextlib import contextmanager
import functools
import logging
import threading
import time
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("Mark.Profiler")


class StageTimer:
    """Context manager for measuring stage execution time."""

    def __init__(self, name: str = "stage"):
        self.name = name
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.elapsed: float = 0.0

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.perf_counter()
        self.elapsed = round(self.end_time - self.start_time, 4)
        logger.debug(f"[Profiler] Stage '{self.name}' completed in {self.elapsed:.4f}s")


def timed_stage(stage_name: str):
    """Decorator to time synchronous or asynchronous functions."""
    def decorator(func: Callable):
        if asyncio.iscoroutinefunction(func):
            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                t0 = time.perf_counter()
                try:
                    return await func(*args, **kwargs)
                finally:
                    elapsed = time.perf_counter() - t0
                    logger.debug(f"[Profiler] Async stage '{stage_name}' took {elapsed:.4f}s")
            return async_wrapper
        else:
            @functools.wraps(func)
            def sync_wrapper(*args, **kwargs):
                t0 = time.perf_counter()
                try:
                    return func(*args, **kwargs)
                finally:
                    elapsed = time.perf_counter() - t0
                    logger.debug(f"[Profiler] Sync stage '{stage_name}' took {elapsed:.4f}s")
            return sync_wrapper
    return decorator


class InferenceQueue:
    """
    GPU-aware concurrency gate.
    On a 6 GB VRAM GPU, running multiple LLM inference calls simultaneously causes CUDA
    out-of-memory or forces model layers into system RAM, collapsing throughput.
    This gate guarantees that only 1 GPU inference task executes at any given instant,
    while non-GPU CPU tasks (such as web search, static analysis, audio streaming) run concurrently.
    """

    def __init__(self, max_concurrent_gpu: int = 1):
        self._semaphore = threading.Semaphore(max_concurrent_gpu)
        self._async_semaphore = None
        self._lock = threading.Lock()

    def acquire(self, timeout: float = 60.0) -> bool:
        """Acquires synchronous GPU inference token."""
        return self._semaphore.acquire(timeout=timeout)

    def release(self):
        """Releases synchronous GPU inference token."""
        self._semaphore.release()

    @contextmanager
    def guard(self, timeout: float = 60.0):
        acquired = self._semaphore.acquire(timeout=timeout)
        if not acquired:
            raise TimeoutError(f"InferenceQueue: timed out waiting for GPU after {timeout}s")
        try:
            yield
        finally:
            self._semaphore.release()

    async def async_guard(self):
        """Async context manager for coroutines."""
        if self._async_semaphore is None:
            with self._lock:
                if self._async_semaphore is None:
                    self._async_semaphore = asyncio.Semaphore(1)
        async with self._async_semaphore:
            yield


# Global inference gate
inference_gate = InferenceQueue(max_concurrent_gpu=1)
