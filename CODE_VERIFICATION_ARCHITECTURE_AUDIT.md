# MARK CODE VERIFICATION & ENGINEERING SYSTEM — ARCHITECTURE AUDIT

## 1. Executive Summary

Mark currently features a preliminary code engine (`backend/code_engine/`) capable of extracting fenced code blocks from chat replies, running static regex-based safety checks (`SecuritySandbox`), identifying local Python/Node.js toolchains (`ToolchainManager`), validating basic syntax/balanced delimiters, and executing simple targeted repairs.

However, the existing system lacks:
1. Deep algorithmic correctness verification and automated test generation.
2. Sandboxed remote/online compilation (Judge0) for toolchains unavailable on the local host (such as C/C++ GCC/Clang).
3. Documentation-grounded API verification against official references before code execution.
4. Language-specific static analysis and linting (mypy, ruff, clang-tidy, ESLint).
5. Immutable code artifact lifecycle management with cryptographic content hashing (`sha256`).
6. Guarantees that PDF generation strictly embeds the exact verified code artifact rather than re-prompting the LLM to draft code anew.
7. Structured error classification taxonomies and evidence-based repair loops with reproducible test inputs.

This audit details the existing architecture, reusable assets, missing capabilities, security boundaries, and the proposed implementation plan for the new **Code Verification Engine**.

---

## 2. Comprehensive Subsystem Audit

### 2.1 Code Generation Intent Detection & Routing
- **Current State**: Mark does not classify code intent upfront before chat streaming. Ollama generates markdown text, and `app.py:verify_and_enrich_chat_response()` parses code blocks retroactively. In PDF generation, `detect_pdf_intent()` detects document generation, and `detect_document_type()` identifies `code` or `report`.
- **Gap**: Complex coding requests (e.g., "Implement a Binary Search Tree in C with all traversals") should be routed through a dedicated Code Verification Pipeline that conducts documentation retrieval, test suite planning, sandbox execution/Judge0 verification, and artifact registration before or alongside delivery.
- **Reusable Component**: `backend/engine.py:detect_user_intent()`, `backend/specialized/technical_docs.py:TechnicalDocsResolver`.

### 2.2 Models & Inference Execution
- **Current State**: 
  - Chat & general queries: `MODEL = "qwen3.5:4b"` (Ollama).
  - Code repair: `app.py:repair_chat_code_snippet()` calls `qwen3.5:4b` with system prompt `"You are a specialized code repair engine. Return only the raw corrected code."`.
  - Installed models in Ollama: `qwen3.5:4b` (3.3 GB) and `qwen2.5-coder:7b` (4.7 GB).
- **Opportunity**: `qwen2.5-coder:7b` is already present in Ollama! It can be preferentially utilized for code repair, test generation, and algorithmic edge-case derivation without downloading any new weights.

### 2.3 Prompt Construction & Context Injection
- **Current State**: System prompts inject conversation memory, web search context (`<web_search_results>`), and authoritative hardware specs (`<authoritative_hardware_spec>` from RM0090).
- **Gap**: Code prompts do not currently instruct the model to provide verifiable standalone programs or structured test inputs when unit testing is requested.

### 2.4 Code Extraction, Normalization & Language Detection
- **Current State**: `backend/code_engine/engine.py:extract_code_blocks()` extracts triple-backtick markdown blocks. `ToolchainManager.normalize_language()` maps tags (e.g., `py`, `python`, `python3` -> `python`; `c`, `h` -> `c`; `cpp`, `cxx`, `cc` -> `cpp`; `js`, `javascript` -> `javascript`). Fallback regex detects `def` (Python), `#include` (C), `function` (JS).
- **Gap**: No normalization of tabs vs spaces, BOM headers, trailing whitespace, or extraction of multi-file projects / separate unit test files.

### 2.5 Local Toolchains & Host Compilers Status
Host inspection on Windows reveals:
- **Python**: `C:\Projects\Mark\.venv\Scripts\python.exe` (Python 3.12.10) — **Available**
- **Node.js**: `C:\Program Files\nodejs\node.exe` (v26.4.0) — **Available**
- **Java**: `javac 27` & `java version 27` (build 27+35-2325) — **Available**
- **GCC / Clang / MSVC (`cl.exe`)**: Not installed on host PATH — **Unavailable locally**
- **Docker**: Not installed on host — **Unavailable**
- **Implication**: Local execution can safely compile and test Python, JavaScript, and Java. For C, C++, Rust, and Go, Mark requires **Judge0** integration for online sandboxed compilation and execution, or truthful `MISSING_TOOLCHAIN` reporting if Judge0 is unconfigured.

### 2.6 Local Execution & Sandbox Architecture
- **Current State**: `SecuritySandbox.run_isolated()` creates a temporary directory, strips sensitive environment variables (`AWS_*`, `TOKEN`, `KEY`, `PASSWORD`), applies a timeout (3.5s default), and caps stdout/stderr at 64KB. Static pre-check blocks network access, shell commands (`rmdir`, `winreg`, `ctypes`, `subprocess`), and sensitive paths (`Windows`, `Program Files`, `.ssh`, `.gemini`).
- **Gap**: Process execution uses host subprocesses on Windows without OS-level container isolation or memory quotas. No support for passing stdin test cases programmatically.

### 2.7 Code Storage & Artifact Lifecycle
- **Current State**: Code exists transiently in string responses. No content-addressed artifact repository exists for code.
- **Gap**: If code is repaired or verified, downstream consumers (such as the PDF generator) have no guarantee they are using the exact verified binary/source artifact. Code can be re-hallucinated or drifted.

### 2.8 PDF Generation & Code Integrity
- **Current State**: `backend/pdf/generator.py` drafts the PDF content section-by-section using Ollama LLM prompts. While `quality_inspector.py` inspects the code syntax, the LLM often re-writes or fragments code into multiple disjoint sections (as observed in the 16-page BST PDF defect).
- **Solution Required**: Strict Code Integrity Rule: `Generated Code -> Verified Artifact Store (SHA-256) -> PDF Renderer`. The PDF generator must embed the immutable verified artifact directly, never re-prompting an LLM to generate or paraphrase the code.

### 2.9 Background Tasks & Cancellation
- **Current State**: `GenerationState` tracks generation status (`idle`, `planning`, `drafting`, `validating`, `ready`, `cancelled`), and `request_cancel()` aborts the active HTTP streaming socket to Ollama immediately.
- **Integration**: The Code Verification Engine must respect this cancellation architecture. When a task is cancelled, any active Judge0 polling or local compilation subprocesses must be terminated immediately.

### 2.10 Research Pipeline & Technical Documentation Integration
- **Current State**: `backend/specialized/technical_docs.py` contains verified RM0090 hardware registers and official domain definitions (`python.org`, `cppreference.com`, `st.com`, `espressif.com`, `developer.mozilla.org`).
- **Integration Point**: The Code Verification Engine can invoke `technical_docs_resolver` and `SearchManager` to verify API claims (e.g. verifying whether a C function or Python method signature is real before compilation).

---

## 3. Reusable Components

| Component | Location | Role in Code Verification Engine |
|-----------|----------|----------------------------------|
| `SecuritySandbox` | `backend/code_engine/sandbox.py` | Static security inspection, environment stripping, temporary directories. |
| `ToolchainManager` | `backend/code_engine/toolchain.py` | Host toolchain detection, language aliases, consent-based install proposals. |
| `CodeBlock`, `TestResult`, `VerificationResult`, `VerificationStatus` | `backend/code_engine/models.py` | Base data models to be expanded with verification job IDs and SHA-256 hashes. |
| `TechnicalDocsResolver` | `backend/specialized/technical_docs.py` | Authoritative specifications (RM0090, ISO C, cppreference). |
| `SearchManager` & Search Providers | `backend/search_providers/` | Web research for API signatures and official docs. |
| `PDFArtifactStore` | `backend/pdf/storage.py` | Storage primitives for persisting verified artifacts. |
| `QualityInspector` | `backend/pdf/quality_inspector.py` | Pre-delivery validation and corrupted operator detection. |

---

## 4. Missing Capabilities to Implement

1. **Judge0 Execution Provider (`backend/code_engine/judge0.py`)**:
   - Client for Judge0 CE (submissions, authentication token/RapidAPI, polling, stdout/stderr/compile output, language ID mapping, timeout/memory tracking).
   - Circuit-breaker and timeout handling.
2. **Code Artifact Store (`backend/code_engine/artifact_store.py`)**:
   - SHA-256 content-addressable storage for code versions, test suites, static analysis reports, and verification certificates.
   - Invalidation on source mutation.
3. **Automated Test Generator & Runner (`backend/code_engine/test_runner.py`)**:
   - Automated unit test generation for algorithms (BST, sorting, data structures).
   - Differential testing and stdin/stdout test runner.
4. **Intelligent Error Classifier (`backend/code_engine/classifier.py`)**:
   - Classification of compiler errors, runtime exceptions, memory leaks, test assertions, and timeouts.
5. **AI Code Repair Loop (`backend/code_engine/repair.py`)**:
   - Structured diagnostic feedback loop with bounded retries (default 3), sending exact compiler/test outputs to `qwen2.5-coder:7b` / `qwen3.5:4b`.
6. **Static Analysis Adapters (`backend/code_engine/static_analysis.py`)**:
   - Python AST analysis + linter checks, JavaScript syntax checking, and C/C++ structural/operator checks.
7. **Documentation Cross-Check Adapter (`backend/code_engine/doc_verifier.py`)**:
   - Verification of API signatures against official language specifications and retrieved web documentation.
8. **Frontend UI Code Verification Panel (`frontend/app.js` & `frontend/index.html`)**:
   - Rich collapsible verification card showing compilation, static analysis, unit test results (passing/failed), and source hash.
9. **PDF Generator Verified Code Integration (`backend/pdf/generator.py`)**:
   - Direct embedding of verified code artifacts without LLM re-generation, with honest compiler status badges.

---

## 5. Security & Isolation Architecture

- **Host Privilege Protection**: Untrusted code execution must never run with unrestricted host access.
- **Environment Scrubbing**: Complete purge of `AWS_*`, `TOKEN`, `KEY`, `PASSWORD`, `GEMINI_*`, `SSH_*` from subprocess environments.
- **Argument Arrays**: All subprocess invocations MUST use structured argument lists (`[binary, arg1, arg2]`), NEVER raw shell strings (`shell=True`).
- **Resource Constraints**: Strict timeouts (`5.0s` for compilation, `3.5s` for execution), stdout/stderr buffers capped at `64KB`.
- **Private Code Confidentiality**: User project files are never sent to external execution providers without explicit configuration. Only the standalone generated code snippet and test cases are dispatched to Judge0.
- **Safe Sandboxed Execution**: For languages without a local sandbox (C/C++), Judge0 provides Docker-isolated execution with non-root user, seccomp, and resource caps.

---

## 6. Proposed Engine Architecture

```
User Prompt (e.g. "Write BST in C")
       │
       ▼
LLM Code Generation (qwen3.5:4b / qwen2.5-coder:7b)
       │
       ▼
Code Verification Orchestrator (CodeVerificationEngine)
  ├─ 1. Code Extraction & Normalization
  ├─ 2. Language & API Detection
  ├─ 3. Documentation Verification (DocVerifier & TechnicalDocsResolver)
  ├─ 4. Static Analysis (StaticAnalyzer)
  ├─ 5. Execution Provider Resolution (LocalToolchain vs Judge0Provider)
  ├─ 6. Automated Test Case Generation & Execution (TestRunner)
  ├─ 7. Error Classification (ErrorClassifier)
  ├─ 8. AI Repair Loop (RepairCoordinator — up to 3 bounded retries)
  └─ 9. Artifact Registration & Hashing (VerifiedCodeArtifactStore)
       │
       ├─────────────────────────────────┐
       ▼                                 ▼
Chat UI (app.py & app.js)        PDF Generator (generator.py)
- Truthful Status Badge          - Exact SHA-256 Verified Artifact
- Expandable Test Matrix         - [COMPILED & TESTED] / [UNCOMPILED]
- Error Trace & Timing           - Unfragmented Unified Program
```

---

## 7. Existing Tests That Must Remain Passing

1. `test_master_system_suite.py` (Tests A through I)
2. `test_code_execution_engine.py` (13 tests)
3. `test_advanced_research_upgrade.py` (13 tests)
4. `test_web_pipeline.py` (19 tests)
5. `tests/test_system_e2e.py` (13 tests)
Total: 67 existing regression tests.
