# Mark Self-Improvement Engine (MSIE) — Comprehensive Architecture Document

## 1. Executive Summary

The **Mark Self-Improvement Engine (MSIE)** is a production-grade evaluation, verification, refinement, and persistent learning subsystem integrated directly into Mark, a local-first conversational AI assistant.

MSIE elevates Mark's reliability, algorithmic correctness, reasoning consistency, and factual integrity by pairing Mark's pinned local generation model (`qwen3.5:4b` running on Ollama) with an independent external evaluator (`openai/gpt-oss-120b` via Groq) governed under a strict **FREE_ONLY** financial safety regime.

---

## 2. Core Architectural Principles & Hardware Alignment

### 2.1 Pinned Single-Model Local Generator
- **Local Model**: `qwen3.5:4b`
- **Inference Runtime**: Ollama (`http://127.0.0.1:11434/api/chat`)
- **Target Hardware**: NVIDIA GeForce RTX 3050 Laptop GPU (6GB VRAM), Intel Core i5 13th Gen, 16GB DDR5 RAM.
- **VRAM Footprint**: Under dynamic FP16/int4 quantization, `qwen3.5:4b` consumes ~3.14 GB to 5.16 GB of local VRAM across context windows from 8K to 32K.
- **Strict Invariance**: `qwen3.5:4b` remains Mark's **only** local generation model. No local evaluator, second model, or multi-model local routing is loaded into GPU VRAM.

### 2.2 Independent External Quality Critic
- **Provider**: Groq API
- **Pinned Model**: `openai/gpt-oss-120b`
- **SDK**: Official `groq` Python SDK (`groq==1.7.0`)
- **Local Resource Utilization**: **0 MB VRAM**, negligible CPU/RAM impact.
- **Role**: Impartial external quality auditor. The Critic evaluates draft responses, flags defects, scores across 8 dimensions, and returns structured JSON guidance. It never acts as Mark's primary generation model.

### 2.3 Empirical Verification as Ground Truth
AI critique is inherently statistical. Mark enforces **Empirical Code & Fact Verification** as absolute ground truth:
- If the Critic claims code is broken, but local compilers (`gcc`, `g++`, Python `ast`/`sys.executable`) verify 100% clean compilation and test execution, the local compiler truth overrides the Critic.
- Conversely, if the Critic approves a response but the local compiler detects a syntax or runtime defect, the compiler forces immediate `REVISE` status.

---

## 3. High-Level System Architecture Diagram

```mermaid
flowchart TD
    User([User Prompt]) --> Filter[Eligibility Filter & Redactor]
    Filter --> PromptInject[Quality Memory Injection]
    PromptInject --> LocalGen["Local Generator (qwen3.5:4b on Ollama)"]
    LocalGen --> InitialCandidate[Draft Response]
    
    InitialCandidate --> CodeBridge["Empirical Verification Bridge (Compilers, AST, Tests)"]
    CodeBridge --> EmpiricalSignals[Empirical Test Signals]
    
    EmpiricalSignals --> SafeGate{"Critic Enabled & Budget OK?"}
    SafeGate -- "No (Local-only mode)" --> LocalPass[Deliver Candidate Response]
    SafeGate -- "Yes" --> Redactor[Secret Redactor & Sanitizer]
    
    Redactor --> GroqCritic["External Critic Service (openai/gpt-oss-120b on Groq)"]
    GroqCritic --> QualityDec[Structured JSON Evaluation]
    
    QualityDec --> DecisionEngine{Quality Decision Engine}
    EmpiricalSignals --> DecisionEngine
    
    DecisionEngine -- "PASS" --> Delivery[Deliver Response with Verified Badges]
    DecisionEngine -- "BLOCK" --> Refusal[Safe Refusal Notice]
    DecisionEngine -- "INCONCLUSIVE" --> Delivery
    DecisionEngine -- "REVISE" --> Refinement["Targeted Refinement Engine (Max 2 Attempts)"]
    
    Refinement --> OllamaRefine["Local Generator (qwen3.5:4b Correction Loop)"]
    OllamaRefine --> RegressionCheck{Regression & Compiler Check}
    RegressionCheck -- "Passed" --> MemoryUpdate["Quality Learning Memory (Persist Lesson)"]
    RegressionCheck -- "Regressed" --> Fallback[Deliver Candidate with Diagnostic Notice]
    MemoryUpdate --> Delivery
```

---

## 4. Subsystem Components & Responsibilities

| Subsystem Component | Module Path | Core Function & Responsibility |
|:---|:---|:---|
| **System Configuration** | `backend/msie/config.py` | Pinned model IDs, rate ceilings, zero-cost rules, environment parsing. |
| **Secret Redactor** | `backend/msie/security.py` | Neutralizes API keys, passwords, bearer tokens, private keys before transmission. |
| **Groq Usage Manager** | `backend/msie/usage_manager.py` | Enforces 20 req/min, 500 req/day, 5k tok/min, 100k tok/day ceilings, circuit breaker. |
| **Task Rubrics** | `backend/msie/rubrics.py` | 10 domain rubrics with weighted scores across 8 standard quality dimensions. |
| **Quality Critic Service** | `backend/msie/critic_service.py` | Executes external evaluation via Groq, parses JSON, handles timeouts and 429s. |
| **Quality Decision Engine** | `backend/msie/decision_engine.py` | Evaluates scores and issues deterministic actions: `PASS`, `REVISE`, `BLOCK`, `INCONCLUSIVE`. |
| **Verification Bridge** | `backend/msie/verification_bridge.py` | Bridges Critic decisions with real compilers, AST parsers, math verifier, and fact checker. |
| **Refinement Engine** | `backend/msie/refinement_engine.py` | Dispatches targeted correction prompt to local `qwen3.5:4b`, defends against regressions. |
| **Quality Learning Memory** | `backend/msie/learning_memory.py` | Persists lessons to `data/quality_memory/quality_lessons.json`, deduplicates, injects guidelines. |
| **Telemetry Dashboard** | `backend/msie/telemetry.py` | Tracks pass/revise/block rates, latencies, tokens, and daily budget counters. |
| **MSIE Orchestrator** | `backend/msie/orchestrator.py` | Master coordinator integrating all components into Mark's request lifecycle. |

---

## 5. Endpoints & Integration

MSIE is exposed via REST endpoints in Mark's backend HTTP server (`app.py`):
- `GET /api/msie/status`: Current Critic configuration, model info, and real-time daily budget telemetry.
- `GET /api/msie/metrics`: Telemetry summary (evaluations, revisions, latency, pass rate, redactions).
- `GET /api/msie/lessons`: List of all learned quality lessons stored in persistent memory.
- `POST /api/msie/evaluate`: Ad-hoc programmatic quality assessment and refinement.
