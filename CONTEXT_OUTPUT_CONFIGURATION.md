# MARK — CONTEXT & OUTPUT EXPANSION CONFIGURATION GUIDE

## 1. Configuration Overview

This guide details all configuration options, runtime hyperparameters, task priority mappings, and memory persistence paths for Mark's expanded context window and output generation system.

The system is optimized for an **Intel Core i5 (13th Gen) with 16 GB RAM and NVIDIA GeForce RTX 3050 Laptop GPU (6,144 MB VRAM)** running Windows 11.

---

## 2. Performance Modes Reference

Modes can be selected dynamically at runtime via `POST /api/performance/mode` or configured programmatically via `model_router.set_performance_mode(mode)`.

```
+---------------+--------------+----------------+---------------------+---------------------------------------------------------+
| MODE NAME     | NUM_CTX      | DEFAULT OUTPUT | VRAM UTILIZATION    | PRIMARY DESIGN INTENT                                   |
+---------------+--------------+----------------+---------------------+---------------------------------------------------------+
| FAST          | 8,192 (8K)   | 512 tokens     | ~4.7 GB (1.3 GB free)| Snappy conversational chat, voice HUD, rapid fact checks |
| BALANCED      | 16,384 (16K) | 2,048 tokens   | ~4.9 GB (1.1 GB free)| Default daily mode: coding, web research, algorithms    |
| QUALITY       | 24,576 (24K) | 4,096 tokens   | ~5.16 GB (838MB free)| Large codebases, whitepapers, comprehensive reports     |
| EXPERIMENTAL  | 32,768 (32K) | 6,144 - 8,192  | ~5.14 GB (Partial CPU| Maximum context capacity; auto-fallback to 24K if needed |
+---------------+--------------+----------------+---------------------+---------------------------------------------------------+
```

### 2.1 Dynamic REST API Endpoint
To set the performance mode:
```http
POST /api/performance/mode HTTP/1.1
Host: 127.0.0.1:8765
Content-Type: application/json

{
  "mode": "QUALITY"
}
```
**Response:**
```json
{
  "success": true,
  "performance_mode": "QUALITY",
  "model": "qwen3.5:4b"
}
```

---

## 3. Task-Specific Priority & Parameter Overrides

The [Model Registry](file:///C:/Projects/Mark/backend/model_router/model_registry.py) overrides defaults based on task type:

```python
# Task Parameter Overrides in backend/model_router/model_registry.py
if task_type in ("code_generation", "code_repair", "debugging"):
    base["temperature"] = 0.1
    base["top_p"] = 0.9
    base["num_ctx"] = max(default_ctx, 16384)
    base["num_predict"] = 4096 if mode in ("QUALITY", "EXPERIMENTAL") else 2048

elif task_type == "complex_reasoning":
    base["temperature"] = 0.2
    base["top_p"] = 0.85
    base["num_ctx"] = max(default_ctx, 16384)
    base["num_predict"] = 4096 if mode in ("QUALITY", "EXPERIMENTAL") else 2048
    # "think": True enabled automatically in routing_policy.py

elif task_type == "pdf_generation":
    base["temperature"] = 0.1
    base["num_ctx"] = max(default_ctx, 16384)
    base["num_predict"] = 8192 if mode == "EXPERIMENTAL" else 4096

elif task_type == "technical_documentation":
    base["temperature"] = 0.1
    base["num_ctx"] = max(default_ctx, 24576 if mode != "FAST" else 8192)
    base["num_predict"] = 8192 if mode == "EXPERIMENTAL" else 4096

elif task_type == "large_project_implementation":
    base["temperature"] = 0.1
    base["num_ctx"] = 32768 if mode == "EXPERIMENTAL" else (24576 if mode == "QUALITY" else 16384)
    base["num_predict"] = 8192 if mode == "EXPERIMENTAL" else (6144 if mode == "QUALITY" else 4096)
```

---

## 4. Conversation History & Memory Configuration

The `ConversationHistoryManager` is governed by `backend/memory/conversation_manager.py`:

### 4.1 Token Budget Ratios
- **`default_budget_ratio`**: `0.70` (Up to 70% of available context allocated to history turns).
- **`safety_reserve`**: `350 tokens` (Prevents tokenization variance overflow).
- **Turn Pruning Rule:** Oldest non-pinned turns are summarized; recent turns fitting within the token budget are retained verbatim.

### 4.2 Pinning Instructions & Project Decisions
Developer constraints and architectural decisions are pinned programmatically:
```python
from backend.memory import conversation_manager

# Pin a permanent rule that survives history pruning
conversation_manager.pin_rule("All database queries must use parameterized prepared statements.")

# Record an architectural decision
conversation_manager.record_decision("Using FastAPI with Pydantic v2 for REST controllers.")
```

---

## 5. Project Checkpointing Configuration

The `ProjectMemoryStore` is located in `backend/memory/project_memory.py`:

- **Primary Checkpoint Path:** `data/project_checkpoints/active_project.json`
- **Fallback Directory:** `%TEMP%/mark_checkpoints/`
- **Tracked State:**
  - `architectural_decisions`: Permanent design commitments.
  - `modified_files`: List of files modified in the active workspace.
  - `completed_milestones`: Finished phases to avoid repeated work.
  - `active_tasks`: Current goals for the session.

---

## 6. Response Truncation & Continuation Tuning

Configured in `backend/model_router/truncation_handler.py`:

```python
# Continuation Parameters
MAX_CONTINUATIONS = 2           # Maximum automated continuation passes
OVERLAP_WINDOW_MAX_CHARS = 40   # Maximum boundary overlap scan for deduplication
CONTINUATION_TIMEOUT_SEC = 60.0 # HTTP socket read timeout per continuation pass
```

- **Safety Guarantee:** If an algorithm or code block reaches max attempts without closing, the engine appends `\n```\n*[Note: Code block closed automatically to maintain valid syntax]*`, preventing corrupted markdown from breaking downstream chat and PDF renderers.

---

## 7. Web Scraping & Research Token Budgets

Configured in `backend/web_scraper.py`:

```python
# Dynamic token budget per scraped URL based on context mode:
def get_dynamic_scraped_token_budget() -> int:
    # FAST Mode: 2,000 tokens
    # BALANCED Mode: 3,500 tokens
    # QUALITY Mode: 5,000 tokens
    # EXPERIMENTAL Mode: 6,000 tokens
```
This allows deep research synthesis to ingest substantially more article prose when 16K, 24K, or 32K context is available.
