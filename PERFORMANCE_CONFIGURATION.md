# MARK — PERFORMANCE CONFIGURATION & TUNING GUIDE

## 1. Configuration Overview

This document provides a comprehensive reference for all performance-related configurations, cache settings, hardware profiles, and runtime parameters within the Mark AI Assistant ecosystem.

All configurations are designed to optimize Mark on local consumer hardware, specifically targeting an **Intel Core i5 (13th Gen, 8C/12T) with 16 GB RAM and NVIDIA GeForce RTX 3050 Laptop GPU (6,144 MB VRAM)** running Windows 11.

---

## 2. Global Hardware Profiles

Mark provides three runtime profiles selectable dynamically via `POST /api/performance/mode` or configurable in `backend/model_router/routing_policy.py`:

```
+--------------------------+-----------------------+-----------------------+-----------------------+
| CONFIGURATION PARAMETER  | FAST PROFILE          | BALANCED (DEFAULT)    | QUALITY PROFILE       |
+--------------------------+-----------------------+-----------------------+-----------------------+
| Active Model             | qwen3.5:4b            | qwen3.5:4b            | qwen3.5:4b            |
| Ollama Context Window    | 2,048 tokens          | 4,096 - 8,192 tokens  | 8,192 tokens          |
| Max Output Tokens        | 256 tokens            | 512 - 2,048 tokens    | 2,048 - 4,096 tokens  |
| Ollama "think" Mode      | Disabled (False)      | Adaptive (Task-based) | Enabled for Complex   |
| Search Timeout           | 1.5 seconds           | 2.5 seconds           | 4.0 seconds           |
| Scrape Concurrency       | 2 pages               | 3 pages               | 5 pages               |
| Max Scraped Tokens       | 1,000 tokens / page   | 2,000 tokens / page   | 3,000 tokens / page   |
| Code Verification Cache  | Enabled               | Enabled               | Enabled               |
| Code Repair Max Retries  | 1 attempt             | 2 attempts            | 3 attempts            |
| TTS Thread Count         | 4 threads             | 8 threads             | 8 threads             |
| Ollama keep_alive        | "10m"                 | "10m"                 | "30m"                 |
+--------------------------+-----------------------+-----------------------+-----------------------+
```

---

## 3. Ollama Runtime Settings

The Ollama client configurations are governed by `backend/model_router/routing_policy.py` and `app.py`:

### 3.1 Key Hyperparameters
- **`model`**: `"qwen3.5:4b"`
  - Enforces single-model residency in GPU VRAM (3,140 MB).
- **`keep_alive`**: `"10m"`
  - Instructs Ollama to keep the model loaded in GPU memory for 10 minutes following the latest request, avoiding cold-start reloads.
- **`think`**: `False` | `True`
  - Set to `False` for `CHAT`, `VOICE`, `WEATHER`, and fast `RESEARCH` to bypass the internal 15–20s thinking deliberation loop and achieve sub-second TTFT.
  - Set to `True` for complex `REASONING` and mathematical derivations where step-by-step cognitive traces are required.
- **`num_ctx`**: `4096` (Conversational) / `8192` (Research & Code)
  - Pre-allocates appropriate KV cache in VRAM (~550 MB for 4K; ~950 MB for 8K) while leaving >1.7 GB VRAM headroom.
- **`temperature`**:
  - `0.1`: Deterministic code generation.
  - `0.2`: Structured weather / JSON output.
  - `0.7`: Natural human conversation.

---

## 4. Multi-Tier Search Cache Tuning

The search cache is managed by `backend/search_providers/cache.py` and backed by `data/search_cache/search_cache.json`.

### 4.1 TTL Configuration
```python
DEFAULT_TTLS = {
    "news": 900,         # 15 minutes (ensures freshness for breaking events)
    "weather": 900,      # 15 minutes (frequent updates for meteorological data)
    "general": 14400,    # 4 hours (balance between caching and web updates)
    "docs": 86400,       # 24 hours (technical docs are highly stable)
}
```

### 4.2 Cache Capacity & Eviction
- **RAM L1 Cache Capacity:** 500 entries (LRU eviction).
- **Disk L2 Persistence:** Atomic JSON dump to `data/search_cache/search_cache.json` on new entries.
- **Cache Invalidation:** Can be purged programmatically via `search_cache.clear()`.

---

## 5. Code Verification Cache Tuning

The code verification cache is managed by `backend/code_engine/artifact_store.py` and stored under `data/code_artifacts/`.

### 5.1 Storage & Hashing
- **Key Derivation:**
  ```python
  cache_key = hashlib.sha256(f"{language}:{code.strip()}".encode("utf-8")).hexdigest()
  ```
- **Storage Location:** `data/code_artifacts/<cache_key>.json`
- **Stored Attributes:** Status, valid flag, exit code, stdout, stderr, execution duration, and toolchain metadata.
- **Warm Cache Performance:** **0.5 ms retrieval time** versus 109.5 ms for local Python execution (219x speedup).

---

## 6. Concurrency & Queue Configuration

Inference concurrency is regulated by `InferenceQueueGate` (`backend/performance/profiler.py`):

```python
# GPU Inference Concurrency Gate
inference_gate = InferenceQueueGate(max_concurrent=1)
```

### 6.1 Tuning Rules
- **`max_concurrent = 1`**: Recommended for 4 GB - 8 GB GPUs (RTX 3050, RTX 4050, GTX 1660 Ti). Prevents concurrent inference jobs from sharing VRAM and causing out-of-memory errors.
- **`max_concurrent = 2`**: Recommended only for systems with $\ge 12\text{ GB}$ VRAM (RTX 4070 Ti, RTX 3080 12GB, RTX 4080).
- **Guard Timeout**: Default `60.0s`. If a generation locks the gate for longer than 60s, pending jobs are notified to prevent indefinite client blocking.

---

## 7. Speech (TTS) & Audio Pipeline Tuning

Kokoro-82M ONNX runs on CPU using multithreaded ONNX Runtime:

```python
# TTS Engine Thread Allocation (backend/voice/tts_engine.py)
session_options.intra_op_num_threads = 8  # Matched to physical P-cores
session_options.execution_mode = ort.ExecutionMode.ORT_PARALLEL
```

### 7.1 Real-Time Factor (RTF)
- **Measured RTF:** `0.506 - 0.543` on Intel Core i5-13th Gen.
- **Synthesizing 2.8s of speech requires ~1.4s of computation.**
- **Token Clause Streaming:** By chunking LLM generation streams at punctuation marks (`.`, `!`, `?`, `;`, `\n`), audio synthesis starts on the first complete sentence, yielding a voice response latency of **~1.1s**.

---

## 8. REST Telemetry Endpoints

Mark exposes real-time performance telemetry for frontends and monitoring tools:

- **`GET /api/performance/mode`**: Returns the active performance mode (`FAST`, `BALANCED`, `QUALITY`) and current model.
- **`POST /api/performance/mode`**: Sets the performance mode (`{"mode": "FAST" | "BALANCED" | "QUALITY"}`).
- **`GET /api/performance/metrics`**: Returns real-time telemetry including:
  - Average TTFT (Time-To-First-Token).
  - Average LLM throughput (tokens/second).
  - Total requests processed.
  - Active VRAM and RAM utilization snapshots.
  - Subsystem latencies (Search, Scrape, Code Engine, PDF, TTS).
