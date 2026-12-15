# MARK — CONTEXT WINDOW & OUTPUT EXPANSION AUDIT

## 1. System Context & Hardware Profile

An engineering audit of Mark was conducted to assess context window scalability, GPU memory consumption, and output generation limits on the target host hardware:
- **Processor:** Intel Core i5-13420H (13th Gen, 8 Cores / 12 Threads)
- **System Memory:** 16 GB DDR5 RAM
- **GPU Accelerator:** NVIDIA GeForce RTX 3050 Laptop GPU (6,144 MB Dedicated GDDR6 VRAM, Driver 572.70, CUDA 12.8)
- **Inference Runtime:** Ollama local daemon on port 11434
- **Active Model:** `qwen3.5:4b` (4.2B parameters, Q4_K_M quantization, 100% layer residency)

---

## 2. Pre-Upgrade Architecture Audit

### 2.1 Model Registry & Options (`backend/model_router/`)
- **Previous Performance Modes:**
  - `FAST`: `num_ctx = 4,096`, `num_predict = 400`
  - `BALANCED`: `num_ctx = 8,192`, `num_predict = 512 - 2,048`
  - `QUALITY`: `num_ctx = 16,384`, `num_predict = 4,096`
- **Missing Capabilities:**
  - No 24K (`num_ctx = 24,576`) or 32K (`num_ctx = 32,768`) profiles.
  - No `EXPERIMENTAL` mode for deep research and heavy multi-file codebases.
  - No formal task-to-context budget prioritization (e.g., coding vs normal chat).
  - No safeguard enforcing `num_predict` compatibility with prompt size.

### 2.2 Conversation History Limitations (`app.py`)
- **Hardcoded History Slice:** Lines 376–384 hardcode `current_history[-15:]` with a flat `content[:4_000]` character cap.
- **Critical Weaknesses:**
  1. Any turns older than 15 are discarded regardless of context availability.
  2. Important project architectural decisions, file edits, and system directives in early turns are lost.
  3. Character slicing at 4,000 characters severs code blocks midway through functions.
  4. History is not token-aware; it cannot expand when 16K or 24K context is active.
  5. No summarization mechanism exists to condense older context into project memory.

### 2.3 Output Truncation Handling (`app.py`)
- **Line 479:** Detects `last_finish_reason == "length"` but merely logs `[Mark] Notice: LLM response reached token length boundary.`
- **Consequence:** Truncated responses, half-completed algorithms, and broken code blocks are delivered to the user without any automated continuation.

---

## 3. Empirical Hardware Baselines

Using direct benchmarking against Ollama and the RTX 3050 GPU, the following empirical measurements were captured:

### 3.1 Context Window Scaling (`qwen3.5:4b` on RTX 3050 6GB)
```
+---------+----------+---------------+----------------+-------------------+--------------------+
| CONTEXT | VRAM USE | VRAM HEADROOM | THROUGHPUT     | INFERENCE STABILITY| GPU VS CPU OFFLOAD |
+---------+----------+---------------+----------------+-------------------+--------------------+
| 8K      | 4,718 MB | 1,284 MB      | 35.6 tokens/s  | 100% Stable       | 100% GPU VRAM      |
| 16K     | 4,900 MB | 1,102 MB      | 36.9 tokens/s  | 100% Stable       | 100% GPU VRAM      |
| 24K     | 5,164 MB | 838 MB        | 37.2 tokens/s  | 100% Stable       | 100% GPU VRAM      |
| 32K     | 5,136 MB | 866 MB        | 16.8 tokens/s  | Degraded Throughput| Partial CPU KV Off |
+---------+----------+---------------+----------------+-------------------+--------------------+
```

### 3.2 Key Hardware Findings
1. **The 24K Sweet Spot:** Up to 24,576 tokens (24K), `qwen3.5:4b` runs with **100% GPU residency at peak generation throughput (~37 tokens/sec)** and maintains 838 MB of free VRAM headroom.
2. **The 32K Boundary:** At 32,768 tokens (32K), Ollama successfully runs without hard crashing, but throughput drops from **37.2 tps down to 16.8 tps (a 54.8% drop)** due to KV-cache memory pressure and partial CPU attention offloading.
3. **Architectural Implication:** 
   - 24K should be the default for `QUALITY` mode.
   - 32K should be an `EXPERIMENTAL` opt-in mode with automatic fallback to 24K under heavy system memory contention.

### 3.3 Output Generation Scaling (Tokens vs Time)
```
+-------------+------------------+---------------------+-------------------+---------------------+
| NUM_PREDICT | TOKENS GENERATED | ELAPSED TIME (SEC)  | THROUGHPUT (TPS)  | CHARACTER COUNT     |
+-------------+------------------+---------------------+-------------------+---------------------+
| 512         | 512              | 23.14 s             | 35.9 tps          | 2,328 chars         |
| 1,024       | 1,024            | 28.85 s             | 35.7 tps          | 4,285 chars         |
| 2,048       | 2,048            | 58.90 s             | 34.9 tps          | 8,251 chars         |
| 4,096 (Est) | 4,096            | ~118 s              | ~34.5 tps         | ~16,500 chars       |
| 8,192 (Est) | 8,192            | ~235 s              | ~34.0 tps         | ~33,000 chars       |
+-------------+------------------+---------------------+-------------------+---------------------+
```

---

## 4. Upgrade Roadmap

1. **Model Router Expansion:** Introduce 8K (`FAST`), 16K (`BALANCED`), 24K (`QUALITY`), and 32K (`EXPERIMENTAL`) with dynamic task priority matrix.
2. **Token-Aware Conversation Manager:** Replace rigid 15-turn character slices with token-budgeted history, automatic older-turn summarization, and project decision tracking.
3. **Project & Codebase Memory:** Implement `ProjectMemoryStore` to retain modified files, architectural checkpoints, and multi-file context.
4. **Automated Truncation & Continuation:** Detect `done_reason == "length"` and unclosed code blocks, triggering non-repetitive streaming continuation.
5. **Research & PDF Context Expansion:** Increase scraped token budget dynamically and align PDF context to 16K/24K.
