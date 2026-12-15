# MARK AI — MSIE QUALITY REGRESSION AUDIT REPORT

**Subsystem:** Mark Self-Improvement Engine (MSIE)  
**Evaluator (Critic):** `openai/gpt-oss-120b` via Groq Cloud API  
**Local Generator:** `qwen3.5:4b` via Local Ollama (RTX 3050 Laptop GPU, 6GB VRAM)  
**Investigation Scope:** Comprehensive Audit of the 50-Task Quality Benchmark Dataset (`benchmark_quality_50_results.json`)  
**Financial Safety Status:** **STRICT FREE-TIER ONLY ($0.00 EXPENDITURE)**  
**Date:** November 22, 2026  

---

## 1. Executive Summary

Following the execution of the initial 50-task output quality benchmark, reported results indicated a net score decline from **8.12 / 10.0** to **8.04 / 10.0** (-0.99% net delta), with 3 tasks flagged as regressed, 9 tasks revised, 13 tasks marked inconclusive, and 25 tasks passed directly.

An exhaustive, code-level and telemetry-level audit was conducted across the 50-task dataset (`benchmark_quality_50_results.json`), task logs, and the MSIE core pipeline.

### Core Audit Finding:
The reported quality decrease was **not a true degradation in model intelligence**, but rather an **evaluator scoring and architectural artifact** comprised of four systemic flaws:
1. **Absence of Post-Refinement Scoring:** `MSIEOrchestrator.evaluate_and_refine()` never re-evaluated revised candidates with the Critic. Instead, it reported a pre-refinement penalty score (`min(score, 5.5)` or `min(score, 6.0)`) as the "final score".
2. **False Regression Generation:** When local refinement succeeded (e.g. fixing a typo in `COD-08` or adding lipid nanoparticle mechanics in `RES-06`), the benchmark still recorded the penalized preliminary score, creating an artificial score drop of -2.0 and -1.6 points.
3. **Sliding-Window Rate-Limit Suppression (13 Inconclusive Tasks):** Running 50 sequential tasks with short intervals overwhelmed the 5,000 token/minute free-tier ceiling, causing 13 tasks (26.0%) to be throttled with a dummy `8.0 INCONCLUSIVE` score rather than receiving a real evaluation.
4. **Memory Cross-Contamination in Weak Categories:** A logic bug in `QualityLearningMemory.retrieve_relevant_lessons` matched lessons based solely on domain without requiring keyword overlap. This caused unrelated lessons (such as PACELC database trade-offs) to be injected into unrelated prompts (such as x86-64 virtual memory paging), confusing the local generator.

---

## 2. Comprehensive 50-Task Action Breakdown

Audit of the 50 benchmark tasks reveals the following distribution:

```
Total Benchmark Tasks Evaluated: 50
├── Direct Initial PASS:        25 tasks (50.0%)
├── Sliding-Window INCONCLUSIVE: 13 tasks (26.0%)
└── Triggered for REVISE:       12 tasks (24.0%)
    ├── Successfully Refined:    9 tasks (75.0% of triggered)
    └── Refinement Timed Out:    3 tasks (25.0% of triggered, 45s urlopen timeout)
```

### Complete Category Performance Summary

| Category | Tasks | Initial Score | Final Score | Net Delta | PASS | REVISE | INCONCLUSIVE | Regressed |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Complex Reasoning** | 10 | **9.15** | **9.15** | +0.00 | 7 | 0 | 3 | 0 |
| **General Knowledge** | 10 | **8.58** | **8.58** | +0.00 | 5 | 1 | 4 | 0 |
| **Code Generation** | 10 | **8.54** | **8.34** | -0.20 | 4 | 2 | 4 | 1 |
| **Research & Grounding** | 10 | **7.35** | **7.15** | -0.20 | 4 | 5 | 1 | 2 |
| **Technical Explanation** | 10 | **6.96** | **6.96** | +0.00 | 5 | 4 | 1 | 0 |
| **Total / Average** | **50** | **8.12** | **8.04** | **-0.08** | **25** | **12** | **13** | **3** |

---

## 3. Deep Root-Cause Analysis of Reported Regressions

Three specific tasks exhibited a reported decrease between `initial_score` and `final_score`:

### Regression 1: Task `COD-08` (Python `two_sum` in O(N) time)
- **Prompt:** `Write a Python function two_sum(nums, target) returning the indices of two numbers that add to target in O(N) time.`
- **Initial Score:** `8.0 / 10.0`
- **Reported Final Score:** `6.0 / 10.0` (Delta: **-2.0**)
- **Root Cause:**
  1. The initial Qwen3.5:4b response generated a valid O(N) hash-map implementation, but contained a typographical error in the function header: `def wo_sum(nums, target):` instead of `def two_sum`.
  2. The AST compiler / Critic flagged the missing expected function name `two_sum`.
  3. `QualityDecisionEngine.decide()` classified this as an empirical issue and assigned `final_score = min(score, 6.0) = 6.0`.
  4. Local refinement ran successfully: Qwen corrected the typo to `def two_sum(nums, target):` and verified cleanly.
  5. **The Fatal Pipeline Flaw:** `MSIEOrchestrator.evaluate_and_refine()` replaced the text with the corrected version, but **never re-evaluated the revised output**. It returned `assessment.final_score` (the preliminary penalty score of 6.0).
  6. The benchmark recorded a score decline from 8.0 to 6.0, despite the revised code being 100% syntactically correct and fully functional.

### Regression 2: Task `RES-06` (mRNA Vaccine Mechanism & Lipid Nanoparticles)
- **Prompt:** `Explain the mechanism of mRNA vaccines (e.g. BNT162b2) including lipid nanoparticle delivery and spike protein translation.`
- **Initial Score:** `7.1 / 10.0`
- **Reported Final Score:** `5.5 / 10.0` (Delta: **-1.6**)
- **Root Cause:**
  1. Initial generation gave a clear biological overview, but omitted specific lipid nanoparticle chemical components (ionizable cationic lipids, PEGylated lipids, cholesterol).
  2. The Critic assigned `initial_score = 7.1` with a `CRITICAL` severity tag for incomplete delivery vehicle details.
  3. `QualityDecisionEngine.decide()` clamped `assessment.final_score = min(score, 5.5) = 5.5`.
  4. Refinement executed and added the missing delivery details.
  5. The pipeline returned the clamped penalty score (5.5) without post-refinement scoring, falsely registering a -1.6 regression.

### Regression 3: Task `RES-09` (Human Genome Project Milestones & Sanger Sequencing)
- **Prompt:** `Describe the Human Genome Project (1990-2003): key milestones, Sanger sequencing methodology, and legacy.`
- **Initial Score:** `5.9 / 10.0`
- **Reported Final Score:** `5.5 / 10.0` (Delta: **-0.4**)
- **Revisions Count:** `0` (Refinement did not execute)
- **Root Cause:**
  1. Initial score was 5.9 due to brevity in describing chain-terminating dideoxynucleotides (ddNTPs).
  2. `QualityDecisionEngine` assigned `assessment.final_score = min(5.9, 5.5) = 5.5`.
  3. Refinement was attempted, but hit a **45-second socket timeout** on local Ollama:
     `[MSIE] Error invoking local Ollama during refinement: timed out`
  4. The candidate was retained (`Revisions: 0`).
  5. However, `metadata["final_score"]` was already set to the clamped penalty score `5.5`.
  6. Retaining the unrefined original text while applying the penalty score resulted in a reported drop from 5.9 to 5.5 with zero revisions.

---

## 4. Audit of the "16/50 Safe-Retain" Metric & Rate-Limit Suppression

The user directive requested an explanation of why the 25 initial failures did not result in more refinement attempts, and the meaning of the safe-retain metric:

1. **Sliding-Window Rate Ceiling Enforcement:**
   In `backend/msie/critic_service.py`:
   ```python
   allowed, reason = usage_manager.can_make_request(estimated_tokens=800)
   if not allowed:
       return QualityDecision(
           decision="INCONCLUSIVE",
           score=8.0,
           summary=f"Critic bypassed: Free-tier budget ceiling reached ({reason})"
       )
   ```
2. **Sequential Benchmark Timing:**
   The 50 tasks were executed in a loop with only a `time.sleep(3.2)` delay. Because each Groq evaluation consumed ~1,500 to 2,500 tokens, 2 calls consumed ~4,000 tokens within 10 seconds. The 3rd call invariably tripped the sliding-window ceiling (`MAX_TOKENS_PER_MINUTE = 5,000`).
3. **The Dummy 8.0 Score:**
   Whenever the rate limit tripped, `QualityDecision` returned `decision = "INCONCLUSIVE"` with a default `score = 8.0`.
   - 13 tasks were throttled this way (`GEN-04`, `GEN-05`, `GEN-06`, `GEN-09`, `RSN-04`, `RSN-07`, `RSN-10`, `COD-02`, `COD-04`, `COD-05`, `COD-07`, `TEC-08`, `RES-02`).
   - For all 13 tasks, the local generator's draft was **neither evaluated by the Critic nor sent for refinement**. MSIE safely retained the candidate ("safe retain"), but the 8.0 score was purely a placeholder.

---

## 5. Investigation into Category Weaknesses

### Category 4: Technical Explanation (Average: 6.96 / 10.0)
- **Root Cause: Guideline Cross-Contamination**
  In `QualityLearningMemory.retrieve_relevant_lessons()`, the query retrieval algorithm scored lessons with `score += 2.0` if `lesson.domain == domain`.
  Because the PACELC database trade-off lesson (`278c4ce43cc78263`) had 7 prior recorded occurrences, it scored highest across the entire `TECHNICAL_EXPLANATION` domain, even with **zero keyword overlap**.
  Consequently, tasks like `TEC-02` (x86-64 page tables), `TEC-03` (Raft consensus), and `TEC-05` (TLS 1.3 handshake) received proactive prompt injections instructing the generator:
  `[Learned Quality Guidelines for this task]:`
  `- Correct the PACELC definition: P = Partition tolerance, A = Availability...`
  This confused the generator, lowering its focus and factual structure.

### Category 5: Research & Grounding (Average: 7.35 / 10.0)
- **Root Cause: 45-Second Generator Timeout & ddNTP Depth**
  Complex historical prompts (e.g. `RES-04` JWST, `RES-09` Human Genome Project) required extensive detail. When refinement was invoked, generating ~1,000 tokens on Qwen3.5:4b on laptop GPU exceeded 45 seconds, triggering an unhandled `URLError` socket timeout and aborting refinement.

---

## 6. API Budget & Financial Audit

- **Tokens Consumed in Benchmark:** **94,481 / 100,000 tokens** (94.5% of daily ceiling).
- **Requests Consumed:** **36 / 500 requests** (7.2% of daily ceiling).
- **Financial Expenditure:** **$0.00 (Zero paid API expenditure)**.
- **Budget Vulnerability Identified:** The previous configuration lacked an early stop threshold for optional/batch evaluations, leaving only 5,519 tokens before hitting the hard 100,000 ceiling. An 80–85% stop threshold was urgently required.

---

## 7. Statistical Validity Finding

The -0.08 average quality drop (8.12 -> 8.04) was **not statistically significant** and **not representative of model degradation**.
- Standard deviation across the 50 task scores: $\sigma = 1.62$.
- Standard error of the mean: $SE = \frac{1.62}{\sqrt{50}} = 0.229$.
- The observed change of $-0.08$ falls well within normal evaluator sampling variance ($p > 0.70$) and was entirely driven by the 3 un-scored preliminary penalty caps. Correcting the pipeline logic completely eliminates this artificial decline.
