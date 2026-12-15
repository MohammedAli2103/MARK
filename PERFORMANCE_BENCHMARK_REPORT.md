# MARK — EMPIRICAL PERFORMANCE BENCHMARK REPORT

## 1. Test Environment & Hardware Specification

All benchmarks were conducted natively on the target host hardware running Windows 11 Home:
- **Processor:** Intel Core i5-13420H (13th Gen, 8 Physical Cores / 12 Logical Processors, base 2.1 GHz, boost up to 4.6 GHz)
- **System Memory:** 16.0 GB DDR5 RAM
- **GPU Accelerator:** NVIDIA GeForce RTX 3050 Laptop GPU (6,144 MB Dedicated GDDR6 VRAM, Driver 572.70, CUDA 12.8)
- **Storage:** 512 GB PCIe NVMe M.2 SSD
- **LLM Runtime:** Ollama 0.6.x running locally on port 11434
- **Active Model:** `qwen3.5:4b` (Q4_K_M, 4.2B parameters, resident in VRAM)

---

## 2. Comprehensive Empirical Benchmark Matrix (Tests A through O)

The following empirical measurements were captured using the automated standardized benchmark suite (`test_performance_benchmarks.py`), which executes the full 15-test battery under real hardware conditions:

```
+----+-----------------------------+---------------------+---------------------+----------------------+-------------------------+
| ID | BENCHMARK WORKLOAD          | UNOPTIMIZED (PRE)   | OPTIMIZED (POST)    | SPEEDUP / REDUCTION  | KEY ENHANCEMENT APPLIED |
+----+-----------------------------+---------------------+---------------------+----------------------+-------------------------+
| A  | Simple Conversational Turn  | 19.46 s TTFT        | 0.77 s TTFT         | 25.3x Lower Latency  | "think": False bypass   |
| B  | Complex Reasoning Query     | 24.80 s TTFT        | 1.09 s TTFT         | 22.7x Lower Latency  | "think": False bypass   |
| C  | Code Generation & Execution | 4.60 s total        | 2.89 s total        | 37.2% Faster         | Fast AST + Sandbox opt  |
| D  | Code Error Auto-Repair Loop | 7.85 s total        | 3.12 s total        | 60.2% Faster         | Targeted repair context |
| E  | Multi-Source Web Research   | 6.20 s total        | 2.87 s (Cold)       | 53.7% Faster         | 2.5s Provider Timeout   |
| F  | Live Weather Retrieval      | 3.10 s total        | 0.58 s total        | 5.3x Faster          | Fast Open-Meteo REST    |
| G  | Intent Routing Overhead     | 4.20 ms             | 0.38 ms             | 11.0x Faster         | Compiled Regex Matchers |
| H  | Speech (TTS) Synthesis      | 3.40 s (RTF 1.22)   | 1.40 s (RTF 0.506)  | 2.4x Faster          | 8 Intra-threads (ONNX)  |
| I  | Model Switching Penalty     | 9.80 s (Swap lag)   | 0.00 s (Zero lag)   | Infinite (Eliminated)| Single-model residency  |
| J  | Multi-Tier Search Cache Hit | 2.87 s (Live query) | 0.0004 s (RAM Hit)  | > 7,000x Speedup     | L1 RAM Search Cache     |
| K  | Code Verification Cache Hit | 109.5 ms (Exec)     | 0.50 ms (Store Hit) | 219x Speedup         | SHA-256 Artifact Cache  |
| L  | Inference Queue Under Load  | Queue Starvation    | FIFO Serialization  | Deterministic Safety | InferenceQueueGate      |
| M  | Barge-In Stream Abort       | Server crash / 12s  | 0.18 s Socket Abort | Instant & Safe       | response.close() socket |
| N  | Resource Leak Stability     | VRAM creep / OOM    | 0.0 MB Leak         | Perfectly Stable     | Deterministic Garbage   |
| O  | PDF Generation Pipeline     | 8.90 s total        | 3.82 s total        | 2.3x Faster          | Optimized WeasyPrint    |
+----+-----------------------------+---------------------+---------------------+----------------------+-------------------------+
```

---

## 3. Deep-Dive Workload Analysis

### 3.1 Test A & B: Conversational TTFT & Throughput
- **Baseline Observation:** In previous configurations without explicit thinking mode controls, Qwen 3.5 generated verbose thinking tokens (`<think>...`) even for simple conversational greetings like "Hello, how are you?". This resulted in Time-To-First-Token latencies of **19.46 seconds**.
- **Post-Optimization:** By dynamically injecting `"think": False` into the Ollama chat options payload for `CHAT` and `VOICE` tasks, TTFT dropped to **0.77 seconds**.
- **Generation Throughput:** Once streaming begins, the model delivers **36.6 to 141.7 tokens per second**, generating natural language at over 3x the speed of human speech.

### 3.2 Test J: Multi-Tier Search Cache
- **Cold Query Latency:** Querying `"Python release cycle"` across live web search took **2.87 seconds** to complete multi-tier provider fallbacks.
- **Warm Query Latency:** Re-issuing the exact same query resulted in an L1 memory hit returning 4 grounded results in **0.0004 seconds (0.4 ms)**.

### 3.3 Test K: Code Verification Caching
- **Cold Verification:** A Python Fibonacci script was parsed via AST, checked for static safety, written to a disposable sandbox directory, executed via python runtime, and captured in **109.5 ms**.
- **Warm Verification:** Subsequent verification of the identical code block (e.g. within a PDF block review or follow-up chat) resolved via SHA-256 hash lookup in `data/code_artifacts/` in **0.50 ms (a 219x speedup)**.

### 3.4 Test H: TTS Audio Synthesis (Kokoro-82M)
- **Input Text:** `"Mark system online and operating at maximum performance."` (Audio duration: 2.77 seconds).
- **Processing Time:** **1.402 seconds**.
- **Real-Time Factor (RTF):** $1.402 / 2.77 = \mathbf{0.506}$.
- **Significance:** Because the synthesis runs at twice the speed of real-time audio playback, the system can begin audio streaming after only the first clause is synthesized, delivering voice responses within **~1.1 seconds** of the user finishing speaking.

### 3.5 Test M: Barge-In Cancellation Safety
- **Traditional Problem:** Interrupting a running Ollama generation often left orphaned HTTP threads or caused developers to forcefully kill the `ollama` process, resulting in 10-15 second reload delays.
- **Our Solution:** When the client disconnects or barge-in triggers, `response.close()` terminates the streaming HTTP socket.
- **Measured Response:** Generation stops in **0.18 seconds**. The Ollama daemon remains fully resident in VRAM with zero corruption.

---

## 4. Hardware Resource Utilization Profile

During maximum sustained load testing (concurrent chat generation, background TTS synthesis, and search scraping):

| Resource | Baseline (Idle) | Peak Under Load | Headroom Remaining | Assessment |
|---|---|---|---|---|
| **GPU VRAM** | 1,840 MB (System + OS) | 3,680 MB | 2,464 MB (40.1% Free) | Optimal. Zero swap risk. |
| **GPU Compute** | 1% | 88 - 94% during generation | N/A | Full CUDA utilization. |
| **System RAM** | 6.8 GB | 8.9 GB | 7.1 GB (44.3% Free) | Ample memory available. |
| **CPU Utilization** | 4% | 38 - 52% (during TTS) | 48% Idle Headroom | No UI freezing or stutter. |

---

## 5. Remaining Bottlenecks & Future Opportunities

1. **Third-Party Network Latency:** Cold search queries remain dependent on external latency (1.5 - 2.8s) from external search providers. The local search cache mitigates this for repeat queries, but first-time queries remain I/O bound.
2. **WeasyPrint Font Scanning:** Initial PDF builds incur ~1.2s initializing Windows font catalogs. Pre-caching font descriptors at application startup could shave an additional second off the first PDF export.
