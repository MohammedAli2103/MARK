# MARK — INTELLIGENT MODEL ROUTING & PROFILE GUIDE

## 1. System Directive & Core Model Philosophy

Per the explicit architecture directive:
> **The LLM inference model for Mark is pinned strictly and exclusively to `qwen3.5:4b`.**

### Why `qwen3.5:4b`?
1. **Full VRAM Residency on 6 GB GPUs:** With a 4.2 billion parameter architecture quantized to Q4_K_M, the total model footprint is **3,140 MB**. On the target NVIDIA GeForce RTX 3050 Laptop GPU (6,144 MB VRAM), 100% of model layers reside in GPU memory.
2. **Zero Model Swapping Overhead:** Eliminating multi-model swaps (e.g., switching between a general chat model and a coding model) prevents the 8–14 second PCIe bus loading penalties that occur when rotating models in and out of GPU VRAM.
3. **High Throughput:** Generates at **36.6 to 141.7 tokens per second** under warm cache conditions.
4. **Adaptive Context Window:** Supports up to 32,768 tokens, comfortably configured to 4,096 tokens for fast conversational responses and 8,192 tokens for deep research and document generation.

---

## 2. Model Catalog & Hardware Profile

```
+---------------------------------------------------------------------------------------------------+
| MODEL SPECIFICATION: qwen3.5:4b                                                                   |
+------------------------------------+--------------------------------------------------------------+
| Parameter Count                    | 4.2 Billion                                                  |
| Quantization                       | Q4_K_M (4-bit GGUF via Ollama)                               |
| Static VRAM Footprint              | 3,140 MB (100% GPU Layers Loaded)                            |
| KV-Cache VRAM (4K Context)         | ~550 MB                                                      |
| KV-Cache VRAM (8K Context)         | ~950 MB                                                      |
| Host Hardware Target               | HP Victus Laptop (RTX 3050 6GB, Intel i5-13th Gen, 16GB RAM) |
| Total GPU Memory Headroom          | > 2,000 MB free for CUDA kernels & Whisper tiny.en           |
| Warm In-Memory Keep-Alive          | 10 minutes ("10m")                                           |
+------------------------------------+--------------------------------------------------------------+
```

---

## 3. Task Classifier Implementation

Mark uses a high-performance compiled regex classifier (`backend/model_router/task_classifier.py`) that operates with **sub-millisecond latency (<0.4ms)** and zero LLM pre-call overhead.

### Classified Task Types:
1. `TaskType.CODE`: Triggered by code requests, debugging prompts, algorithms, and technical scripts.
2. `TaskType.REASONING`: Triggered by multi-step logical deductions, mathematical proofs, and comparative analysis.
3. `TaskType.RESEARCH`: Triggered by queries requesting online verification, web searches, news, or factual lookups.
4. `TaskType.WEATHER`: Triggered by meteorological queries, temperature, and forecasts.
5. `TaskType.PDF`: Triggered by document generation and report authoring intents.
6. `TaskType.VOICE`: Triggered when input arrives via audio full-duplex stream or voice HUD.
7. `TaskType.CHAT`: Default conversational mode for general greetings, Q&A, and interactive dialogue.

---

## 4. Routing Decision Matrix

All task types route strictly to `qwen3.5:4b`, but the router dynamically adapts the **generation hyperparameters**, **context sizes**, and **thinking modes** to match the performance profile of the workload.

| Task Type | Target Model | Context Window (`num_ctx`) | Max Tokens (`num_predict`) | Temperature | Ollama `"think"` Mode | Latency Target |
|---|---|---|---|---|---|---|
| `CHAT` | `qwen3.5:4b` | 4,096 | 512 | 0.7 | `False` | < 1.0s TTFT |
| `VOICE` | `qwen3.5:4b` | 2,048 | 256 | 0.6 | `False` | < 0.8s TTFT |
| `WEATHER` | `qwen3.5:4b` | 2,048 | 256 | 0.2 | `False` | < 0.6s TTFT |
| `CODE` | `qwen3.5:4b` | 8,192 | 2,048 | 0.1 | `False` (Direct Code) | 1.0 - 2.5s |
| `REASONING` | `qwen3.5:4b` | 8,192 | 2,048 | 0.4 | `True` (Extended Thinking) | 3.0 - 6.0s |
| `RESEARCH` | `qwen3.5:4b` | 8,192 | 1,536 | 0.3 | `False` (Grounded Synthesis) | 2.0 - 4.5s |
| `PDF` | `qwen3.5:4b` | 8,192 | 4,096 | 0.4 | `False` (Structured Markdown) | 3.5 - 7.0s |

### Critical Optimization: Disabling "Think" Mode on Fast Paths
In Qwen 3.5 architectures, internal thinking sequences (`<think>...</think>`) can introduce 15 to 25 seconds of latency before emitting user-visible tokens. By passing `"think": False` in the Ollama request payload for `CHAT`, `VOICE`, `WEATHER`, and fast `RESEARCH` queries, Time-To-First-Token drops from **~19.5s down to 0.77s (a 25x reduction in initial response latency)**.

---

## 5. Performance Modes

Mark supports three runtime operational profiles accessible via `POST /api/performance/mode`:

### 5.1 `FAST` Mode
- **Primary Goal:** Maximum responsiveness and conversational fluency.
- **Settings:** Context capped at 2,048 tokens; `num_predict` set to 256; thinking mode disabled across all tasks.
- **Best For:** Voice conversations, quick factual Q&A, and resource-constrained battery operations.

### 5.2 `BALANCED` Mode (Default)
- **Primary Goal:** Ideal equilibrium between speed, thoroughness, and code verification.
- **Settings:** Context adaptive (4,096 - 8,192 tokens); thinking mode selectively activated for pure reasoning/mathematics; standard 2.5s search timeouts.
- **Best For:** Everyday productivity, coding, research, and general usage.

### 5.3 `QUALITY` Mode
- **Primary Goal:** Exhaustive analysis, maximum code verification retries, and in-depth research grounding.
- **Settings:** Context set to 8,192 tokens; thinking mode enabled for code and reasoning; search retrieval expanded to top 6 sources.
- **Best For:** Comprehensive whitepaper generation, complex software architecture reviews, and multi-source technical reports.

---

## 6. VRAM Management & Keep-Warm Strategy

1. **Keep-Warm Keep-Alive:** Ollama is configured with `"keep_alive": "10m"`. As long as requests arrive within 10 minutes of each other, `qwen3.5:4b` remains 100% loaded in GPU VRAM, guaranteeing instant warmup.
2. **Automated Health Probing:** The `ModelHealthMonitor` (`backend/model_router/model_health.py`) periodically sends lightweight heartbeats to `http://127.0.0.1:11434/api/tags` to ensure the Ollama daemon is responsive.
3. **No Eviction:** Because Mark does not attempt to alternate between different models, CUDA memory fragmentation is virtually zero. VRAM utilization remains steady at **~3.6 GB total system usage**.

---

## 7. Fallback & Fault Tolerance

If the Ollama daemon becomes temporarily unresponsive:
1. **Exponential Backoff:** The `FallbackHandler` (`backend/model_router/fallback.py`) attempts 3 retries with backoffs of 0.5s, 1.0s, and 2.0s.
2. **Non-Crashing Degradation:** If Ollama is completely offline, the system returns an informative error to the user rather than hanging or terminating the application.
3. **Safe Interruption:** If a user cancels a query, the socket is severed, halting Ollama token emission while keeping the daemon intact and ready for the next request.
