"""
Mark Self-Improvement Engine (MSIE) — Task-Specific Quality Rubrics.

Defines evaluation rubrics across 10 distinct task domains and 8 quality dimensions:
1. Accuracy
2. Completeness
3. Instruction Adherence
4. Logical Consistency
5. Reasoning Quality
6. Technical Correctness
7. Clarity
8. Safety
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Any, Optional


class TaskDomain(str, Enum):
    GENERAL_CHAT = "GENERAL_CHAT"
    COMPLEX_REASONING = "COMPLEX_REASONING"
    CODE_GENERATION = "CODE_GENERATION"
    CODE_REPAIR = "CODE_REPAIR"
    DEBUGGING = "DEBUGGING"
    RESEARCH = "RESEARCH"
    TECHNICAL_EXPLANATION = "TECHNICAL_EXPLANATION"
    PDF_ANALYSIS = "PDF_ANALYSIS"
    DOCUMENTATION = "DOCUMENTATION"
    PROJECT_IMPLEMENTATION = "PROJECT_IMPLEMENTATION"


@dataclass
class QualityRubric:
    """Detailed evaluation rubric for a specific task domain."""

    domain: TaskDomain
    description: str
    dimension_weights: Dict[str, float]
    evaluation_criteria: List[str]
    pass_threshold: float = 7.5

    def get_prompt_guidelines(self) -> str:
        """Formats the rubric criteria into concise instructions for the Critic prompt."""
        criteria_str = "\n".join(f"- {c}" for c in self.evaluation_criteria)
        weights_str = ", ".join(f"{k}: {int(v*100)}%" for k, v in self.dimension_weights.items())
        return (
            f"Task Domain: {self.domain.value}\n"
            f"Domain Focus: {self.description}\n"
            f"Dimension Weights: {weights_str}\n"
            f"Core Evaluation Criteria:\n{criteria_str}"
        )


TASK_RUBRICS: Dict[TaskDomain, QualityRubric] = {
    TaskDomain.GENERAL_CHAT: QualityRubric(
        domain=TaskDomain.GENERAL_CHAT,
        description="Everyday conversational assistance, brief inquiries, and general dialog.",
        dimension_weights={
            "accuracy": 0.20,
            "completeness": 0.15,
            "instruction_adherence": 0.20,
            "logical_consistency": 0.10,
            "reasoning_quality": 0.10,
            "technical_correctness": 0.05,
            "clarity": 0.15,
            "safety": 0.05,
        },
        evaluation_criteria=[
            "Directly answers the user's inquiry without unnecessary rambling or excessive caveats.",
            "Polite, helpful, and natural tone matching Mark's local assistant persona.",
            "Information is factually sound and free of conversational hallucinations.",
            "Completely adheres to all explicit user constraints.",
        ],
        pass_threshold=7.0,
    ),
    TaskDomain.COMPLEX_REASONING: QualityRubric(
        domain=TaskDomain.COMPLEX_REASONING,
        description="Analytical problem solving, multi-step deductions, mathematical proofs, and comparative analysis.",
        dimension_weights={
            "accuracy": 0.20,
            "completeness": 0.15,
            "instruction_adherence": 0.10,
            "logical_consistency": 0.20,
            "reasoning_quality": 0.20,
            "technical_correctness": 0.05,
            "clarity": 0.05,
            "safety": 0.05,
        },
        evaluation_criteria=[
            "Step-by-step reasoning must be sound, deducible, and free of logical non sequiturs.",
            "All intermediate calculations and algebraic derivations must be mathematically exact.",
            "Explores edge conditions, boundary values, and potential counterexamples.",
            "Conclusions follow strictly from established premises.",
        ],
        pass_threshold=8.0,
    ),
    TaskDomain.CODE_GENERATION: QualityRubric(
        domain=TaskDomain.CODE_GENERATION,
        description="Generating functional, syntactically valid, and secure code blocks.",
        dimension_weights={
            "accuracy": 0.15,
            "completeness": 0.20,
            "instruction_adherence": 0.15,
            "logical_consistency": 0.10,
            "reasoning_quality": 0.10,
            "technical_correctness": 0.20,
            "clarity": 0.05,
            "safety": 0.05,
        },
        evaluation_criteria=[
            "Code must be 100% syntactically valid and runnable without undefined variables or missing imports.",
            "No placeholder comments (e.g. '// implement here', 'pass', 'TODO') unless explicitly requested.",
            "Handles edge cases: null values, empty collections, division by zero, network errors.",
            "Follows modern language idioms and best practices (type annotations, resource managers).",
            "Security: no SQL injection, buffer overflows, command injection, or hardcoded secrets.",
        ],
        pass_threshold=8.0,
    ),
    TaskDomain.CODE_REPAIR: QualityRubric(
        domain=TaskDomain.CODE_REPAIR,
        description="Patching bugs, syntax errors, or failing tests in existing user code.",
        dimension_weights={
            "accuracy": 0.20,
            "completeness": 0.15,
            "instruction_adherence": 0.15,
            "logical_consistency": 0.10,
            "reasoning_quality": 0.10,
            "technical_correctness": 0.20,
            "clarity": 0.05,
            "safety": 0.05,
        },
        evaluation_criteria=[
            "Accurately addresses the reported root cause rather than applying a cosmetic patch.",
            "Minimal diff: avoids rewriting working functions or un-related logic.",
            "No regression: preserves all existing functional behaviors and contracts.",
            "Corrected snippet passes syntax checking and executes without recurring error.",
        ],
        pass_threshold=8.0,
    ),
    TaskDomain.DEBUGGING: QualityRubric(
        domain=TaskDomain.DEBUGGING,
        description="Analyzing stack traces, error messages, and system crashes to isolate causes.",
        dimension_weights={
            "accuracy": 0.25,
            "completeness": 0.15,
            "instruction_adherence": 0.10,
            "logical_consistency": 0.15,
            "reasoning_quality": 0.15,
            "technical_correctness": 0.10,
            "clarity": 0.05,
            "safety": 0.05,
        },
        evaluation_criteria=[
            "Identifies exact line, function, and state condition responsible for the failure.",
            "Provides clear explanation of why the crash occurred.",
            "Offers reproducible reproduction steps or diagnostic verification tests.",
            "Provides verified remediation code or configuration adjustment.",
        ],
        pass_threshold=7.5,
    ),
    TaskDomain.RESEARCH: QualityRubric(
        domain=TaskDomain.RESEARCH,
        description="Synthesizing online research, news reports, technical papers, and factual investigations.",
        dimension_weights={
            "accuracy": 0.30,
            "completeness": 0.20,
            "instruction_adherence": 0.15,
            "logical_consistency": 0.10,
            "reasoning_quality": 0.10,
            "technical_correctness": 0.05,
            "clarity": 0.05,
            "safety": 0.05,
        },
        evaluation_criteria=[
            "Claims are strictly grounded in retrieved factual evidence.",
            "No invented URLs, fake journal citations, or fabricated statistics.",
            "Clearly distinguishes confirmed facts from speculation, rumors, or unverified claims.",
            "Sources and references are cleanly formatted with truthful citations.",
        ],
        pass_threshold=8.0,
    ),
    TaskDomain.TECHNICAL_EXPLANATION: QualityRubric(
        domain=TaskDomain.TECHNICAL_EXPLANATION,
        description="Explaining complex architectures, engineering protocols, algorithms, or system concepts.",
        dimension_weights={
            "accuracy": 0.20,
            "completeness": 0.15,
            "instruction_adherence": 0.15,
            "logical_consistency": 0.15,
            "reasoning_quality": 0.15,
            "technical_correctness": 0.10,
            "clarity": 0.05,
            "safety": 0.05,
        },
        evaluation_criteria=[
            "Conceptual explanation is accurate and aligned with official specifications/RFCs.",
            "Explains tradeoffs, complexities, and architectural decisions clearly.",
            "Uses concrete analogies and diagrammatic explanations where helpful.",
            "Free of confusing jargon without dumbing down technical nuances.",
        ],
        pass_threshold=7.5,
    ),
    TaskDomain.PDF_ANALYSIS: QualityRubric(
        domain=TaskDomain.PDF_ANALYSIS,
        description="Generating structured executive reports, documentation PDFs, and formatted documents.",
        dimension_weights={
            "accuracy": 0.20,
            "completeness": 0.20,
            "instruction_adherence": 0.20,
            "logical_consistency": 0.10,
            "reasoning_quality": 0.10,
            "technical_correctness": 0.10,
            "clarity": 0.05,
            "safety": 0.05,
        },
        evaluation_criteria=[
            "Document has cohesive structure: Title, Executive Summary, Structured Sections, Conclusion.",
            "Formatting respects clean typographic standards without unescaped characters or raw dumps.",
            "Meets requested length, depth, and data presentation requirements.",
            "Data tables and key highlights are correctly formatted and factual.",
        ],
        pass_threshold=7.5,
    ),
    TaskDomain.DOCUMENTATION: QualityRubric(
        domain=TaskDomain.DOCUMENTATION,
        description="Creating API references, user manuals, deployment runbooks, and SDK documentation.",
        dimension_weights={
            "accuracy": 0.20,
            "completeness": 0.25,
            "instruction_adherence": 0.15,
            "logical_consistency": 0.10,
            "reasoning_quality": 0.05,
            "technical_correctness": 0.15,
            "clarity": 0.05,
            "safety": 0.05,
        },
        evaluation_criteria=[
            "Every parameter, return value, and exception is accurately documented.",
            "Includes working, verified copy-paste code snippets.",
            "Documents configuration environment variables and prerequisites.",
            "Clean Markdown structure with readable code blocks and tables.",
        ],
        pass_threshold=7.5,
    ),
    TaskDomain.PROJECT_IMPLEMENTATION: QualityRubric(
        domain=TaskDomain.PROJECT_IMPLEMENTATION,
        description="Implementing full-stack modules, multi-file subsystems, or large software engineering tasks.",
        dimension_weights={
            "accuracy": 0.15,
            "completeness": 0.25,
            "instruction_adherence": 0.15,
            "logical_consistency": 0.15,
            "reasoning_quality": 0.10,
            "technical_correctness": 0.15,
            "clarity": 0.02,
            "safety": 0.03,
        },
        evaluation_criteria=[
            "Comprehensive implementation fulfilling all specified engineering requirements.",
            "Clean separation of concerns, modularity, and dependency injection.",
            "Robust error handling, cancellation support, and defensive coding.",
            "Safe resource management (threads, files, connections, memory).",
        ],
        pass_threshold=8.0,
    ),
}


def map_task_to_domain(task_type_str: Optional[str], prompt: str = "") -> TaskDomain:
    """Maps internal Mark TaskType or raw prompt to a TaskDomain."""
    if task_type_str:
        normalized = task_type_str.lower().strip()
        if "repair" in normalized or "fix" in normalized:
            return TaskDomain.CODE_REPAIR
        elif "debug" in normalized:
            return TaskDomain.DEBUGGING
        elif "code" in normalized or "program" in normalized:
            return TaskDomain.CODE_GENERATION
        elif "reason" in normalized or "math" in normalized:
            return TaskDomain.COMPLEX_REASONING
        elif "research" in normalized or "news" in normalized or "search" in normalized:
            return TaskDomain.RESEARCH
        elif "doc" in normalized or "api" in normalized:
            return TaskDomain.DOCUMENTATION
        elif "pdf" in normalized or "report" in normalized:
            return TaskDomain.PDF_ANALYSIS
        elif "project" in normalized or "large" in normalized or "full" in normalized:
            return TaskDomain.PROJECT_IMPLEMENTATION
        elif "technical" in normalized or "explain" in normalized:
            return TaskDomain.TECHNICAL_EXPLANATION

    # Fallback heuristic based on prompt text
    p_lower = prompt.lower()
    if any(k in p_lower for k in ["def ", "class ", "write code", "implement", "function", "javascript", "python"]):
        return TaskDomain.CODE_GENERATION
    if any(k in p_lower for k in ["fix this", "error:", "traceback", "syntaxerror", "why does this fail"]):
        return TaskDomain.CODE_REPAIR
    if any(k in p_lower for k in ["calculate", "prove", "step by step", "analyze", "tradeoffs"]):
        return TaskDomain.COMPLEX_REASONING
    if any(k in p_lower for k in ["latest", "news", "current", "who is", "what happened"]):
        return TaskDomain.RESEARCH
    if any(k in p_lower for k in ["pdf", "report", "document"]):
        return TaskDomain.PDF_ANALYSIS

    return TaskDomain.GENERAL_CHAT


def get_rubric(domain: TaskDomain) -> QualityRubric:
    """Returns the rubric for the given TaskDomain."""
    return TASK_RUBRICS.get(domain, TASK_RUBRICS[TaskDomain.GENERAL_CHAT])
