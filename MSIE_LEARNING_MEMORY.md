# Mark Self-Improvement Engine (MSIE) — Persistent Quality Learning Memory

## 1. Overview

The **Quality Learning Memory** subsystem gives Mark persistent "institutional memory". Every time a defect is identified, repaired, and empirically verified, a generalizable quality lesson is extracted and committed to long-term disk storage in `data/quality_memory/quality_lessons.json`.

Before Mark generates responses for new user requests, relevant quality lessons are retrieved from memory and proactively injected into `qwen3.5:4b`'s system context, preventing Mark from repeating previous mistakes.

---

## 2. Lesson Schema

Each verified quality lesson is stored with the following schema:

```json
{
  "id": "7f8b9a12c34d5e6f",
  "pattern": "Missing bounds check in binary search algorithm",
  "correction": "Ensure low <= high condition and check mid index boundaries before recursion",
  "domain": "CODE_GENERATION",
  "tags": [
    "binary_search",
    "bounds",
    "check",
    "algorithm",
    "recursion"
  ],
  "occurrences": 3,
  "first_seen": "2026-11-22T08:14:22Z",
  "last_seen": "2026-11-22T09:12:05Z",
  "verified": true
}
```

### Field Definitions
- **`id`**: 16-character SHA-256 hash computed over `"{domain}:{normalized_pattern}"`.
- **`pattern`**: Normalized description of the detected defect.
- **`correction`**: Actionable rule or constraint that prevents the error.
- **`domain`**: The task domain rubric (e.g. `CODE_GENERATION`, `COMPLEX_REASONING`).
- **`tags`**: Extracted non-stopword tokens (length > 3) for indexing and matching.
- **`occurrences`**: Number of times this defect pattern has been audited and resolved.
- **`first_seen` / `last_seen`**: ISO UTC timestamps for temporal tracking.
- **`verified`**: Boolean indicating empirical compiler or test verification.

---

## 3. Deduplication Algorithm

To prevent memory bloat and identical entries, `record_lesson()` runs a two-tier deduplication check:

1. **Exact ID Check**: If `generate_id(pattern, domain)` exists in the dictionary, `occurrences` is incremented, `last_seen` is updated, and the existing record is returned.
2. **Semantic Keyword Overlap**:
   $$\text{Similarity} = \frac{|T_{\text{candidate}} \cap T_{\text{existing}}|}{|T_{\text{candidate}} \cup T_{\text{existing}}|}$$
   If $\text{Similarity} \ge 0.40$ or $|T_{\text{candidate}} \cap T_{\text{existing}}| \ge 3$ keywords in the same domain:
   - The lesson is recognized as a recurring instance of the same pattern.
   - `existing.occurrences += 1`
   - `existing.last_seen = now()`
   - `existing.correction` is updated if the new guidance is more detailed.
   - **Zero duplicate records are created.**

---

## 4. Prompt Injection Mechanism

When a user submits a prompt, `MSIEOrchestrator` invokes `retrieve_relevant_lessons(prompt, domain, max_lessons=2)` before the LLM request is sent to Ollama:

```python
# In backend/app.py: internal_chat()
quality_guidelines = msie_orchestrator.get_prompt_injection_guidelines(
    message, getattr(route_dec, "task_type", None)
)
if quality_guidelines:
    sys_content = f"{sys_content}\n{quality_guidelines}"
```

### Injected Context Format
```text
[Learned Quality Guidelines for this task]:
- Ensure low <= high condition and check mid index boundaries before recursion
- Always wrap socket.connect in try/except OSError with timeout configured
```

This proactive priming guides `qwen3.5:4b` to produce higher quality drafts on the **first turn**, reducing the frequency of required revisions and conserving free-tier evaluation quota.

---

## 5. Storage Persistence & Permissions Resilience

- **Atomic Writes**: Written to `.tmp` file and atomically renamed to prevent corruption during unexpected shutdowns.
- **Windows Sandbox ACL Fallback**: If Windows standard sandbox permissions restrict writing to `data/quality_memory/`, the memory automatically redirects to `tempfile.gettempdir() / "mark_quality_memory"` with zero interruption.
- **Restart Survival**: Unit test `test_14_learning_memory_restart_persistence` proves 100% data retention across simulated process restarts.
