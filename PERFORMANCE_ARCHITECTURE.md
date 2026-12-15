# MARK — SYSTEM PERFORMANCE ARCHITECTURE

## 1. Executive Overview

Mark's performance optimization architecture transforms the local AI assistant into a low-latency, deterministic, resource-efficient runtime. The architecture is engineered specifically for local execution on Windows 11 with mid-tier GPU acceleration (NVIDIA GeForce RTX 3050 Laptop GPU, 6,144 MB VRAM, Intel Core i5 13th-Gen H-series 8-core CPU, 16 GB DDR5 RAM).

### Core Optimization Tenets:
1. **Zero-Sacrifice Integrity:** Optimization never disables code verification, web source grounding, or PDF validation.
2. **Dedicated VRAM Residency:** Pinned exclusively to `qwen3.5:4b` (3,140 MB VRAM footprint), eliminating model thrashing across tasks.
3. **Multi-Tier Hierarchical Caching:** Instant retrieval for repeated web queries (<0.5ms) and previously verified code ASTs/hashes (0.5ms vs 109.5ms).
4. **Adaptive Inference Routing:** Differentiates chat, reasoning, code, research, weather, and voice pipelines to apply optimal generation options (`think: False` for sub-second conversational turns; reasoning enabled for analytical queries).
5. **Safe Stream Interruption:** Graceful client socket termination immediately frees inference queues without terminating the Ollama server process.

---

## 2. High-Level System Architecture Diagram

```
+---------------------------------------------------------------------------------------------------+
|                                         USER INTERFACE                                            |
|                  Web Chat (SSE Streaming)  |  Voice Interface (Full Duplex / HUD)                 |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
|                                      APPLICATION GATEWAY (app.py)                                 |
|   - Request Intake & Non-blocking Dispatch                                                        |
|   - Telemetry Profiling Hooks (@timed_stage, performance_monitor)                                 |
|   - Client Disconnection / Barge-in Socket Handler (response.close())                             |
+---------------------------------------------------------------------------------------------------+
         |                                        |                                        |
         v                                        v                                        v
+--------------------+                  +--------------------+                  +--------------------+
| TASK CLASSIFIER    |                  | MULTI-TIER SEARCH  |                  | CODE VERIFICATION  |
|  & MODEL ROUTER    |                  |      CACHE         |                  |   ARTIFACT CACHE   |
| (backend/          |                  | (backend/          |                  | (backend/          |
|  model_router/)    |                  |  search_providers/ |                  |  code_engine/)     |
|                    |                  |  cache.py)         |                  |                    |
| - Fast Regex (<0.5ms)|                | - RAM L1 Cache     |                  | - SHA-256 Keying   |
| - Task Profiles    |                  | - Disk L2 Cache    |                  | - AST/Lint Cache   |
| - Pinned qwen3.5:4b|                  | - TTL Enforced     |                  | - 0.5ms Warm Hit   |
+--------------------+                  +--------------------+                  +--------------------+
         |                                        |                                        |
         +-------------------+--------------------+----------------------------------------+
                             |
                             v
+---------------------------------------------------------------------------------------------------+
|                                     INFERENCE QUEUE GATE                                          |
|                          (backend/performance/profiler.py -> inference_gate)                      |
|   - Concurrency Serialization: 1 Active Heavy LLM Generation on GPU (RTX 3050 VRAM Bound)         |
|   - Bounded Timeouts (60s Guard)                                                                  |
|   - Non-blocking Queuing for Pending Requests                                                     |
+---------------------------------------------------------------------------------------------------+
                             |
                             v
+---------------------------------------------------------------------------------------------------+
|                                  LOCAL INFERENCE ENGINE (Ollama)                                  |
|                          qwen3.5:4b resident in GPU VRAM (3,140 MB / 6,144 MB)                     |
|   - Keep-Warm Keep-Alive: "10m"                                                                   |
|   - Adaptive num_ctx & num_predict                                                                |
|   - Dynamic "think": False for simple chat/voice/weather; True for reasoning                      |
+---------------------------------------------------------------------------------------------------+
         |                                        |                                        |
         v                                        v                                        v
+--------------------+                  +--------------------+                  +--------------------+
|  TTS AUDIO PIPELINE|                  | RESEARCH PIPELINE  |                  | PDF GENERATION     |
| (Kokoro-82M ONNX)  |                  | (ddgs / scrape)    |                  | (WeasyPrint)       |
| - 8 CPU Threads    |                  | - 2.5s Timeout     |                  | - Paged Rendering  |
| - Sentence Clauses |                  | - Async Scraping   |                  | - Quality Checked  |
| - RTF ~ 0.50       |                  | - 2000-Tok Bound   |                  | - Code Badged      |
+--------------------+                  +--------------------+                  +--------------------+
```

---

## 3. End-to-End Request Lifecycle & Timings

### 3.1 Simple Conversational Turn
| Stage | Component | Typical Latency | Description |
|---|---|---|---|
| 1. Intake | `app.py` / HTTP POST | 0.8 ms | Request parsing and telemetry initialization. |
| 2. Classification | `TaskClassifier` | 0.2 ms | Compiled regex detects general conversation; maps to `TaskType.CHAT`. |
| 3. Routing Policy | `RoutingPolicy` | 0.1 ms | Selects `qwen3.5:4b` with options `{num_ctx: 4096, num_predict: 512, "think": False}`. |
| 4. Queue Gate | `InferenceQueueGate` | 0.1 ms | Acquires generation slot (immediate if no GPU collision). |
| 5. Time-to-First-Token | Ollama (`qwen3.5:4b`) | 650 - 780 ms | First token streamed to SSE client buffer. |
| 6. Generation Stream | Ollama (`qwen3.5:4b`) | 36.6 - 141.7 tps | Complete 60-token response generated in ~0.65s. |
| 7. Cleanup & Metrics | `PerformanceMonitor` | 0.4 ms | Telemetry stored; queue slot released. |
| **Total Turnaround** | | **~1.45 s** | Responsive, natural conversational pacing. |

### 3.2 Web Research & Grounding Turn
| Stage | Component | Cold Latency | Warm Cache Latency | Description |
|---|---|---|---|---|
| 1. Intake & Routing | `model_router` | 0.5 ms | 0.5 ms | Classified as `RESEARCH`. |
| 2. Search Retrieval | `SearchCacheManager` | 1,800 - 2,800 ms | **0.4 ms** | Hits DuckDuckGo HTML / DDGS on miss; memory cache on hit. |
| 3. Content Scraping | `web_scraper` | 600 - 1,200 ms | **0.0 ms** | Bounded async scraping (2,000 token limit per page). |
| 4. Synthesis Generation | Ollama (`qwen3.5:4b`) | 2,100 ms | 2,100 ms | Grounded response with markdown links and citations. |
| **Total Turnaround** | | **~4.5 - 6.1 s** | **~2.1 s** | Over 60% latency reduction on repeat queries. |

### 3.3 Code Generation & Verification Turn
| Stage | Component | Cold Latency | Warm Cache Latency | Description |
|---|---|---|---|---|
| 1. Generation | Ollama (`qwen3.5:4b`) | 2,800 ms | 2,800 ms | Model writes algorithm block. |
| 2. Code Extraction | `CodeEngine` regex | 0.8 ms | 0.8 ms | Parses markdown language fences. |
| 3. Artifact Store Check | `CodeArtifactStore` | 109.5 ms (exec) | **0.5 ms (hit)** | SHA-256 hash lookup in `data/code_artifacts`. |
| 4. Sandbox Execution | `SecuritySandbox` | 95.0 ms | 0.0 ms | Process isolation with `ignore_cleanup_errors=True`. |
| 5. Badge Enrichment | `app.py` | 0.3 ms | 0.3 ms | Attaches `[VERIFIED] PYTHON` status badge to message. |
| **Total Turnaround** | | **~3.0 s** | **~2.8 s** | Eliminates redundant subprocess compilation overhead. |

---

## 4. Hardware Resource Allocation Strategy

### 4.1 GPU / VRAM Allocation (NVIDIA GeForce RTX 3050 Laptop - 6,144 MB)
- **Model VRAM Allocation:** `qwen3.5:4b` weights occupy **3,140 MB**.
- **Context KV-Cache VRAM Allocation:** ~550 MB at 4,096 tokens; ~950 MB at 8,192 tokens.
- **Whisper Acoustic Wake Spotter:** ~250 MB (FP16 `tiny.en` on CUDA).
- **Available Headroom:** **>1,750 MB free VRAM** at all times, preventing out-of-memory crashes and CUDA memory fragmentation.

### 4.2 CPU Threading Strategy (Intel Core i5 13th-Gen H-Series)
- **Physical Cores:** 8 | **Logical Processors:** 12
- **Kokoro-82M TTS:** Configured with `intra_op_num_threads=8` bound to high-throughput compute cores, delivering an audio Real-Time Factor (RTF) of **0.506 - 0.543** (synthesizes 2.8s audio in 1.4s).
- **OpenWakeWord ONNX:** 2 background worker threads.
- **Python Asyncio Event Loop:** Main thread manages HTTP server, SSE streams, and task scheduling without blocking.
- **Subprocess Pool:** Sandbox executions run in isolated child processes with process tree termination.

---

## 5. Memory Management & Cache Hierarchy

### 5.1 Search Cache (`backend/search_providers/cache.py`)
- **L1 RAM Cache:** Thread-safe dictionary caching top 500 query responses.
- **L2 Disk Cache:** Persistent JSON storage in `data/search_cache/search_cache.json`.
- **Differential TTL Policy:**
  - News & Weather: 15 minutes (900s).
  - General Web Search: 4 hours (14,400s).
  - Technical Documentation: 24 hours (86,400s).
- **Access Latency:** < 0.5 ms for memory hits.

### 5.2 Code Verification Cache (`backend/code_engine/artifact_store.py`)
- **Keying Scheme:** SHA-256 digest of normalized code text + language identifier.
- **Storage Directory:** `data/code_artifacts/`.
- **Payload:** Serialized verification outcome, execution status, exit code, stdout, stderr, execution duration, and timestamp.
- **Speedup:** Reduces verification latency from ~110ms down to **0.5ms (219x speedup)**.

---

## 6. Concurrency & Queue Architecture

### 6.1 `InferenceQueueGate`
- **Location:** `backend/performance/profiler.py`
- **Mechanism:** Asynchronous concurrency semaphore (`asyncio.Semaphore(1)`) with thread-safe acquisition fallback.
- **Policy:** Exactly **one** heavy LLM generation is dispatched to the RTX 3050 at any given time. If a second user request arrives while the model is generating:
  1. The second request enters the non-blocking FIFO queue.
  2. Bounded wait timeout: 60.0s.
  3. Preempts starvation and prevents CUDA memory thrashing.
- **Parallel I/O:** Web search requests, document scraping, weather queries, and TTS audio preprocessing run fully concurrent with LLM inference.

---

## 7. Interruption, Barge-In & Cancellation Mechanics

```
User Speaks / Presses "Stop" 
            |
            v
Frontend Aborts SSE / Voice Client
            |
            v
HTTP Disconnect Detected in app.py
            |
            v
response.close() Called on Active Ollama HTTP Stream
            |
            v
Ollama Aborts Generation Loop Immediately (< 0.2s)
            |
            v
InferenceQueueGate Releases GPU Slot
            |
            v
Ollama Process Remains Healthy & Resident (PID Untouched)
```

1. **Non-Destructive Interruption:** Mark never terminates the `ollama.exe` server process to cancel inference. Terminating the process causes server restart delays of 10-15 seconds and drops warm VRAM caching.
2. **Socket Termination:** In `app.py`, client disconnections trigger `response.close()` on the active httpx/requests generator, causing the Ollama backend to cease token generation within **180ms**.
3. **Queue Eviction:** The `InferenceQueueGate` context manager safely executes its `finally` block, releasing the GPU slot for immediate subsequent requests.
