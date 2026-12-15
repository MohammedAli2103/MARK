# MARK — CONTEXT WINDOW & OUTPUT EXPANSION ARCHITECTURE

## 1. Architectural Mission & Core Philosophy

This architecture elevates Mark's processing capacity by expanding its context window from a legacy 4K/8K baseline up to **24K production stable** and **32K experimental**, while increasing maximum output generation from 512 tokens up to **4,096 tokens (standard)** and **6,144–8,192 tokens (deep thinking / long tasks)**.

The entire architecture is engineered around two core principles:
1. **Single-Model Fidelity:** Strictly uses `qwen3.5:4b` exclusively. No multi-model swapping, ensuring dedicated VRAM residency without swap latency.
2. **Independent Dual-Control:** Context capacity (`num_ctx`) and output budgets (`num_predict`) are decoupled and controlled independently. Expanding the context window to 24K or 32K **does not** force Mark to become unnecessarily verbose during casual conversation.

---

## 2. High-Level System Architecture Diagram

```
+---------------------------------------------------------------------------------------------------+
|                                         USER REQUEST INTAKE                                       |
|                                Web Chat / Voice HUD / API Request                                 |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
|                               INTELLIGENT MODEL ROUTER & CLASSIFIER                               |
|                                     (backend/model_router/)                                       |
|  - Task Classifier (<0.4ms): Classifies into 11 workload categories                               |
|  - Routing Policy: Maps task -> Context Priority (LOW/MED/HIGH/VERY_HIGH)                         |
|  - Output Priority Engine: Maps task -> Output Priority (SHORT/MED/HIGH/VERY_HIGH)                 |
|  - Dynamic "think" Flag: True for Complex Reasoning; False for Conversational/Voice/Code          |
|  - Hardware VRAM Safety Gate: Auto-downgrades 32K -> 24K if free VRAM < 750 MB                    |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
|                         TOKEN-AWARE CONVERSATION & MEMORY MANAGER                                 |
|                                    (backend/memory/)                                              |
|  +-------------------------------------+  +----------------------------------------------------+  |
|  |     ConversationHistoryManager      |  |                ProjectMemoryStore                  |  |
|  | - Token-Budgeted Dynamic Turns      |  | - Checkpoint Persistence (active_project.json)     |  |
|  | - Pinned User Rules & Directives    |  | - Tracked Modified Files                           |  |
|  | - Architectural Decisions Buffer    |  | - Completed Milestones & Active Goals              |  |
|  | - Rolling Summary of Older Turns    |  | - Intelligent Relevant Codebase File Selector      |  |
|  +-------------------------------------+  +----------------------------------------------------+  |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
|                                     INFERENCE QUEUE GATE                                          |
|                          (backend/performance/profiler.py -> inference_gate)                      |
|  - GPU Concurrency Serialization (1 Heavy LLM Job on RTX 3050 VRAM at a time)                     |
|  - Parallel Async I/O for Search Scraping and TTS Audio Preprocessing                             |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
|                                  LOCAL INFERENCE ENGINE (Ollama)                                  |
|                         qwen3.5:4b resident in GPU VRAM (3,140 MB baseline)                       |
|  - Context Allocated: 8K (FAST) | 16K (BALANCED) | 24K (QUALITY) | 32K (EXPERIMENTAL)             |
|  - Output Limits: 512 (SHORT) | 2,048 (MEDIUM) | 4,096 (HIGH) | 8,192 (VERY HIGH)                 |
|  - Hard Invariant: num_predict <= 0.45 * num_ctx                                                  |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
|                            TRUNCATION & CONTINUATION SUBSYSTEM                                    |
|                         (backend/model_router/truncation_handler.py)                              |
|  - Truncation Detection: Checks finish_reason == 'length' and unclosed ``` code fences            |
|  - Seamless Continuation: Dispatches non-repetitive continuation prompt without pleasantries       |
|  - Overlap Merging: Synthesizes chunks avoiding duplicated boundary tokens (Max 2 iterations)     |
+---------------------------------------------------------------------------------------------------+
```

---

## 3. Performance Mode Context & Output Configurations

Mark supports four runtime performance modes:

```
+--------------------+---------------------+----------------------+----------------------+-----------------------+
| CONFIGURATION      | FAST MODE           | BALANCED (DEFAULT)   | QUALITY MODE         | EXPERIMENTAL MODE     |
+--------------------+---------------------+----------------------+----------------------+-----------------------+
| Context Window     | 8,192 tokens (8K)   | 16,384 tokens (16K)  | 24,576 tokens (24K)  | 32,768 tokens (32K)   |
| Default Output     | 512 tokens          | 2,048 tokens         | 4,096 tokens         | 6,144 - 8,192 tokens  |
| VRAM Footprint     | ~4.7 GB             | ~4.9 GB              | ~5.16 GB             | ~5.14 GB (Partial CPU)|
| Generation Speed   | 35.6 - 36.5 tps     | 36.0 - 37.0 tps      | 36.5 - 37.5 tps      | 16.8 tps              |
| Recommended For    | Voice, Quick Q&A    | Daily Coding, Web    | Large Codebases, PDF | Deep Multi-File Work  |
| Fallback Policy    | Fixed               | Fixed                | Fixed                | Auto-downgrade to 24K |
+--------------------+---------------------+----------------------+----------------------+-----------------------+
```

---

## 4. Task-Based Priority Matrix

Workload types map dynamically to specialized context and output budgets, ensuring resources are preserved during ordinary chat and concentrated during heavy engineering:

| Task Type | Context Priority | Target Context (`num_ctx`) | Output Priority | Max Output (`num_predict`) | Thinking Mode |
|---|---|---|---|---|---|
| `GENERAL_CHAT` | LOW | 8,192 (or 16K) | SHORT | 512 | `False` |
| `VOICE_CONVERSATION` | LOW | 4,096 – 8,192 | SHORT | 256 – 350 | `False` |
| `WEATHER` | LOW | 4,096 – 8,192 | SHORT | 350 | `False` |
| `CODE_GENERATION` | HIGH | 16,384 – 24,576 | HIGH | 2,048 – 4,096 | `False` |
| `CODE_REPAIR / DEBUGGING` | HIGH | 16,384 – 24,576 | HIGH | 2,048 – 4,096 | `False` |
| `COMPLEX_REASONING` | HIGH | 16,384 – 24,576 | HIGH | 4,096 | `True` (Extended Thinking) |
| `RESEARCH_SYNTHESIS` | HIGH | 16,384 – 24,576 | HIGH | 2,048 – 4,096 | `False` |
| `PDF_GENERATION` | HIGH | 16,384 – 24,576 | VERY HIGH | 4,096 – 8,192 | `False` |
| `TECHNICAL_DOCUMENTATION` | HIGH | 24,576 | VERY HIGH | 4,096 – 8,192 | `False` |
| `LARGE_PROJECT_IMPLEMENTATION` | VERY HIGH | 24,576 – 32,768 | VERY HIGH | 6,144 – 8,192 | `False` |

### Hard Safety Invariant
The generation output budget must never crowd out the context prompt. The system strictly enforces:
$$\text{num\_predict} \le \min\left(\text{task\_predict}, \lfloor 0.45 \times \text{num\_ctx} \rfloor\right)$$

---

## 5. Token-Aware Conversation & Memory Architecture

### 5.1 Dynamic Token Budgeting
Instead of a rigid 15-turn slice with arbitrary 4,000-character caps, `ConversationHistoryManager` allocates a dynamic token budget for conversation history:
$$\text{Budget}_{\text{history}} = \min\left(0.70 \times \text{num\_ctx}, \text{num\_ctx} - \text{tokens}_{\text{sys}} - \text{tokens}_{\text{user}} - \text{tokens}_{\text{project}} - \text{num\_predict} - \text{Reserve}\right)$$

### 5.2 Preservation of Critical Directives
The manager never prunes:
1. **Pinned User Rules:** Explicit developer constraints (e.g. "always use snake_case", "include unit tests").
2. **Active Project Decisions:** Extracted architectural commitments (e.g. "using PostgreSQL", "qwen3.5:4b pinned").
3. **Active Project Checkpoint:** The persistent snapshot of modified files, completed milestones, and active goals.

### 5.3 Automated Older-Turn Summarization
When the total history exceeds $\text{Budget}_{\text{history}}$:
1. The most recent turns that fit within the budget are preserved verbatim.
2. Older turns are summarized into a concise, structured block:
   ```xml
   <conversation_summary>
   Older conversational turns (12 turns summarized):
   - User inquired: How do we configure microservices?
   - Assistant delivered: Microservice Architecture, Containerization Strategy
   - Assistant provided: Docker Compose configuration
   </conversation_summary>
   ```
3. The summary is injected into the augmented system prompt, preventing context overflow while maintaining historical continuity across dozens of turns.

---

## 6. Project & Codebase Memory Architecture

The `ProjectMemoryStore` (`backend/memory/project_memory.py`) enables Mark to work with large codebases across restarts:
- **Persistence:** Saved atomically as `data/project_checkpoints/active_project.json` with fallback to system temp storage.
- **Tracked Attributes:**
  - `architectural_decisions`: Permanent record of chosen frameworks, databases, and patterns.
  - `modified_files`: Ordered list of files edited during the project.
  - `completed_milestones`: Checkpoints achieved so work is never repeated.
  - `active_tasks`: Pending goals for the active session.
- **Relevant File Selection:** When working on codebases, `select_relevant_codebase_files` uses lexical and keyword scoring to select the top 5 most relevant files ($<50\text{ KB}$ each) rather than dumping whole repositories into context.

---

## 7. Response Truncation & Seamless Continuation Engine

When an LLM response is cut off at a token limit or within a code block:
1. **Diagnostic Inspection:** `TruncationHandler.inspect(text, finish_reason)` identifies:
   - `finish_reason == "length"`
   - Unclosed code blocks (odd count of ```` ``` ```` fences)
   - Abrupt syntax termination (e.g. trailing `,`, `(`, `[`, `{`, `=`)
2. **Continuation Prompting:** Dispatches a minimal continuation prompt:
   *"Your previous response was cut off inside a python block. Continue the code and response exactly from where you left off. Do NOT repeat previous lines, and do NOT add conversational commentary. Resume immediately:"*
3. **Overlap Merging:** Scans for token overlaps up to 40 characters between the tail of the base response and the head of the continuation chunk, merging them seamlessly into a single unbroken document.
4. **Loop Protection:** Bounded to at most **2 continuation cycles** with an honest syntax closer if limits are exhausted.
