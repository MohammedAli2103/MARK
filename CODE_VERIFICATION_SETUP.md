# MARK CODE VERIFICATION SYSTEM — SETUP & CONFIGURATION GUIDE

## 1. Overview

Mark features a modular, multi-tier Code Verification Engine that executes code locally where toolchains are present, offloads to Judge0 for remote sandboxed execution, and provides truthful status reporting when toolchains are unavailable.

---

## 2. Environment Variables & Configuration

Configure the following environment variables in your `.env` file or operating system environment:

| Variable | Default Value | Description |
|----------|---------------|-------------|
| `JUDGE0_URL` | `https://judge0-ce.p.rapidapi.com` | Base URL for Judge0 CE API (or self-hosted `http://localhost:2358`). |
| `JUDGE0_API_KEY` | *(empty)* | API key for Judge0 (required for RapidAPI managed service). |
| `JUDGE0_HOST` | `judge0-ce.p.rapidapi.com` | RapidAPI host header (required when using RapidAPI). |
| `DISABLE_JUDGE0` | `0` | Set to `1` to disable remote Judge0 execution completely. |
| `MARK_CODE_MODEL` | `qwen2.5-coder:7b` | Preferred Ollama model for code repair and test derivation. |
| `MARK_MODEL` | `qwen3.5:4b` | Default Ollama model for general conversation and fallback. |
| `OLLAMA_URL` | `http://127.0.0.1:11434/api/chat` | Endpoint for local Ollama chat and code repair. |

---

## 3. Host Toolchain Installation Options

Local validation executes with zero network latency inside disposable sandboxes.

### Python (Active)
- Installed: Python 3.12 (`.venv/Scripts/python.exe`)
- Features: Syntax checking via `ast.parse`, isolated script execution, stdin/stdout unit testing.

### Node.js (Active)
- Installed: Node.js v26.4.0 (`C:\Program Files\nodejs\node.exe`)
- Features: Syntax validation via `node -c`, isolated script execution.

### Java (Active)
- Installed: Java Development Kit 27 (`javac 27`, `java 27`)
- Features: Subprocess compilation and execution with class path isolation.

### C & C++ (Optional Local Setup)
If you wish to compile C and C++ code locally instead of using Judge0:
1. **Via MSYS2 / MinGW-w64**:
   ```powershell
   winget install MSYS2.MSYS2
   # In MSYS2 terminal:
   pacman -S mingw-w64-ucrt-x86_64-gcc
   # Add C:\msys64\ucrt64\bin to system PATH
   ```
2. **Verify Installation**:
   ```powershell
   gcc --version
   g++ --version
   ```
Mark's `ToolchainManager` will automatically detect `gcc` on PATH and switch C/C++ execution from remote/uncompiled to local compilation.

---

## 4. Configuring Judge0 Online Execution

Judge0 allows sandboxed compilation and testing of C, C++, Rust, Go, and C# without installing local compilers.

### Option A: Self-Hosted Judge0 (Recommended for Private / Unlimited Use)
1. Run Judge0 CE via Docker:
   ```bash
   git clone https://github.com/judge0/judge0.git
   cd judge0
   docker-compose up -d db redis
   docker-compose up -d
   ```
2. Set Mark's environment variable:
   ```powershell
   $env:JUDGE0_URL = "http://localhost:2358"
   $env:JUDGE0_API_KEY = ""
   ```

### Option B: RapidAPI Managed Judge0
1. Sign up on [RapidAPI Judge0 CE](https://rapidapi.com/hermanzdosilovic/api/judge0-ce).
2. Set credentials:
   ```powershell
   $env:JUDGE0_URL = "https://judge0-ce.p.rapidapi.com"
   $env:JUDGE0_API_KEY = "your-rapidapi-key"
   $env:JUDGE0_HOST = "judge0-ce.p.rapidapi.com"
   ```

---

## 5. How to Add a New Execution Provider

To add an alternative online or containerized execution provider (e.g. Piston, Wandbox, or local Podman):

1. **Create Provider Client**:
   Create `backend/code_engine/providers/my_provider.py` implementing the standard execution method:
   ```python
   class MyExecutionProvider:
       def execute(self, code: str, language: str, test_inputs: List[Dict]) -> VerificationResult:
           ...
   ```
2. **Register in Orchestrator**:
   In `backend/code_engine/orchestrator.py:CodeVerificationEngine._execute_code_pipeline()`, add your provider to the resolution cascade:
   ```python
   if my_provider.is_available():
       return my_provider.execute(code, lang, test_inputs)
   ```

---

## 6. How to Add Support for a New Language

1. **Register in Toolchain Manager**:
   Add language aliases and binary probes to `TOOLCHAIN_CATALOG` in `backend/code_engine/toolchain.py`.
2. **Add Execution Adapter**:
   Add execution logic in `backend/code_engine/local_executor.py` (e.g. `execute_rust`).
3. **Map Judge0 Language ID**:
   Add the language ID to `DEFAULT_LANGUAGE_MAP` in `backend/code_engine/judge0.py`.
4. **Add Static Rules**:
   Add language-specific delimiter or syntax checks in `backend/code_engine/static_analyzer.py`.
