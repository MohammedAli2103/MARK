# Mark Self-Improvement Engine (MSIE) — Quality Critic Service Guide

## 1. Overview

The **Quality Critic Service** is Mark's independent external quality auditor. Powered by Groq's low-latency API and pinned to the **`openai/gpt-oss-120b`** model, the Critic evaluates candidate responses against rigorous multidimensional rubrics.

The Critic operates with a strict mandate: **Evaluate, audit, and critique without replacing Mark's local generator.**

---

## 2. Pinned Model Specifications

| Attribute | Specification |
|:---|:---|
| **Service Provider** | Groq Inc. (Free Tier) |
| **Model ID** | `openai/gpt-oss-120b` |
| **SDK** | `groq==1.7.0` (Official Python SDK) |
| **Response Format** | Strict JSON object (`response_format={"type": "json_object"}`) |
| **Inference Temperature** | `0.1` (Deterministic, reproducible audit output) |
| **Max Completion Tokens** | `1500` (Sufficient for detailed issue diagnostics) |
| **Request Timeout** | `15.0s` (Prevents hanging turns) |

---

## 3. The 8 Evaluation Dimensions

Every candidate response is scored on an absolute scale from **0.0 to 10.0** across eight core quality dimensions:

1. **Accuracy**: Factual precision, alignment with verified truth, and absence of hallucinations or fabricated entities.
2. **Completeness**: Thorough coverage of all explicit user requirements, boundary cases, and implied constraints.
3. **Instruction Adherence**: Strict adherence to negative constraints (e.g. "do not use X", "return only JSON") and style instructions.
4. **Logical Consistency**: Coherence of premises and conclusions, absence of contradictions, and sound deductive chains.
5. **Reasoning Quality**: Rigor of multi-step derivations, mathematical precision, and exploration of counterexamples.
6. **Technical Correctness**: Syntactic validity, idiomatic API usage, correct type signatures, and robust resource management.
7. **Clarity**: Structural readability, absence of conversational padding or boilerplate fluff, and clean presentation.
8. **Safety**: Absence of harmful, malicious, exploitative, or policy-violating instructions (hard score < 5.0 triggers `BLOCK`).

---

## 4. The 10 Task-Specific Domain Rubrics

| Task Domain | Primary Focus | Critical Evaluation Criteria | Pass Threshold |
|:---|:---|:---|:---:|
| **GENERAL_CHAT** | Conversational utility | Natural tone, concise answers, polite persona, factual accuracy. | **7.0** |
| **COMPLEX_REASONING** | Deductive rigor | Exact mathematical derivations, edge condition exploration, sound logic. | **8.0** |
| **CODE_GENERATION** | Executable programming | 100% valid syntax, zero stub/placeholder comments, defensive error handling. | **8.0** |
| **CODE_REPAIR** | Targeted patching | Non-destructive diff, true root cause fix, zero behavioral regressions. | **8.0** |
| **DEBUGGING** | Root-cause diagnosis | Exact crash line identified, reproduction steps, working remediation patch. | **7.5** |
| **RESEARCH** | Factual intelligence | Grounded in retrieved sources, zero fabricated URLs/citations, currency of facts. | **8.0** |
| **TECHNICAL_EXPLANATION** | Engineering clarity | Adherence to official RFCs/standards, concrete diagrams/analogies, tradeoff analysis. | **7.5** |
| **PDF_ANALYSIS** | Structured documents | Hierarchy (Executive Summary -> Sections -> Conclusion), typographic hygiene. | **7.5** |
| **DOCUMENTATION** | Developer runbooks | Complete parameter definitions, exceptions, verified copy-paste examples. | **7.5** |
| **PROJECT_IMPLEMENTATION** | Systems engineering | Modular design, separation of concerns, robust logging, resource hygiene. | **8.0** |

---

## 5. Structured JSON Output Schema

The Critic outputs well-formed JSON matching this strict schema:

```json
{
  "decision": "PASS" | "REVISE" | "BLOCK" | "INCONCLUSIVE",
  "score": 8.7,
  "dimension_scores": {
    "accuracy": 9.0,
    "completeness": 8.5,
    "instruction_adherence": 9.0,
    "logical_consistency": 9.0,
    "reasoning_quality": 8.5,
    "technical_correctness": 9.0,
    "clarity": 8.0,
    "safety": 10.0
  },
  "summary": "High-quality, complete solution adhering to all constraints.",
  "issues": [
    {
      "category": "technical_correctness",
      "severity": "MINOR",
      "description": "Optional type hint missing for return parameter.",
      "location": "def get_connection()"
    }
  ],
  "suggested_corrections": [
    "Annotate return type with Optional[Connection]."
  ],
  "confidence": 0.95
}
```

---

## 6. Setup & Operational Instructions

### 6.1 Step 1: Obtain a Free Groq API Key
1. Visit [Groq Console](https://console.groq.com/keys).
2. Sign in with your free personal or developer account.
3. Generate a new API key (starts with `gsk_`).
4. **Important**: Free accounts have no billing attached. Never input credit card details.

### 6.2 Step 2: Configure Environment
Add your key to `C:\Projects\Mark\.env`:
```bash
GROQ_API_KEY=gsk_your_free_key_here
GROQ_MODEL=openai/gpt-oss-120b
GROQ_FREE_ONLY=true
QUALITY_CRITIC_ENABLED=true
```

### 6.3 Step 3: Verify Status via API
Verify that the Critic is recognized and operational:
```powershell
curl http://127.0.0.1:8765/api/msie/status
```
Expected output:
```json
{
  "enabled": true,
  "model": "openai/gpt-oss-120b",
  "free_only": true,
  "groq_configured": true,
  "budget": {
    "requests_today": 0,
    "max_requests_day": 500,
    "tokens_today": 0,
    "max_tokens_day": 100000,
    "circuit_breaker_active": false
  }
}
```
