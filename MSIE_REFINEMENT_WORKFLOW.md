# Mark Self-Improvement Engine (MSIE) — Targeted Refinement Workflow

## 1. Overview

When the **Quality Decision Engine** determines that candidate output contains defects, missing requirements, or compiler errors, it issues an action of **`REVISE`**.

Rather than discarding Mark's answer or invoking an external model to rewrite it, MSIE triggers the **Refinement Engine**. The Refinement Engine constructs a surgical, targeted diagnostic prompt and directs Mark's local generator (`qwen3.5:4b` on Ollama) to repair only the flagged defects while preserving all correct code and explanations.

---

## 2. The Refinement Lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant D as Quality Decision Engine
    participant R as Refinement Engine
    participant M as Quality Learning Memory
    participant G as Local qwen3.5:4b (Ollama)
    participant B as Verification Bridge (Compilers)
    participant U as User Delivery

    D->>R: Action: REVISE (Reasons, Fixes, Candidate)
    R->>M: Retrieve relevant learned guidelines
    M-->>R: Relevant quality guidelines
    R->>G: Send Targeted Revision Prompt (temp=0.2)
    G-->>R: Revised Candidate Response
    R->>R: Regression Sanity Check (Truncation, Code Blocks)
    alt Regressed
        R-->>U: Deliver Original Candidate with Diagnostic Caveat
    else Passed Regression Check
        R->>B: Empirical Compiler & Syntax Re-Verification
        alt Compiler Error
            R-->>U: Deliver Best Effort with Diagnostic Badge
        else Clean Verification
            R->>M: Record Verified Lesson in Persistent Memory
            R-->>U: Deliver Polished, Verified Output
        end
    end
```

---

## 3. Targeted Revision Prompt Engineering

The refinement prompt is carefully engineered to eliminate "amnesia" or unnecessary rewriting:

```text
You are Mark, an expert local AI assistant. A quality audit has reviewed your draft response and flagged specific defects that must be corrected.

=== ORIGINAL USER REQUEST ===
{user_prompt}

=== CURRENT DRAFT ===
{candidate_response}

=== DEFECTS IDENTIFIED ===
- CRITICAL: Missing bounds check in binary search algorithm (Function binary_search)
- MAJOR: Did not handle negative numbers in input validation

=== REQUIRED CORRECTIONS ===
- Add if low > high check before returning -1.
- Validate that all array indices are non-negative.

Relevant Quality Guidelines:
- Always check mid index boundaries before recursive calls

=== INSTRUCTIONS FOR REVISION ===
1. Fix ONLY the specific errors and missing requirements flagged above.
2. Keep all correct explanations, calculations, and code logic completely intact.
3. Do NOT add meta-commentary like 'Here is the revised version' or 'I apologize for the mistake'.
4. Return the full, complete, high-quality revised response directly.
```

---

## 4. Regression Protection Mechanisms

A common risk in multi-turn AI refinement is *regression* — where the model "repairs" a bug by deleting the entire code block, truncating the explanation, or emitting an empty string.

The Refinement Engine enforces strict regression defenses:

1. **Non-Empty Sanity Check**: Rejects any revised response shorter than 10 characters.
2. **Severe Truncation Defense**: If the original candidate was substantial (>200 characters) and the revised version suddenly drops below 20% of the original length, the revision is rejected.
3. **Code Block Stripping Defense**: If the original candidate contained markdown code blocks (```` ``` ````) and the revision contains zero code blocks, the revision is rejected.
4. **Empirical Compiler Validation**: If the candidate contains code, the revised code must pass AST parsing and local compiler checks (`valid=True`). If the revised code fails syntax checking, the candidate response is retained with a diagnostic notice.

---

## 5. Bounded Loop Enforcement (Max 2 Attempts)

To protect local resources, maintain low user latency, and prevent endless revision loops:
- `QUALITY_CRITIC_MAX_REVISIONS = 2`
- If a candidate remains flawed after 2 attempts, the Decision Engine forces a `PASS` action with a `requires_badge=True` flag, ensuring the user is never kept waiting indefinitely and receives Mark's best-effort answer accompanied by an honest diagnostic badge.
