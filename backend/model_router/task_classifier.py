"""
Deterministic, high-speed task classifier for Mark.
Classifies user prompts and pipeline requests in <1ms without invoking an LLM.
"""

from enum import Enum
import re
from typing import Optional


class TaskType(str, Enum):
    GENERAL_CHAT = "general_chat"
    CODE_GENERATION = "code_generation"
    CODE_REPAIR = "code_repair"
    DEBUGGING = "debugging"
    COMPLEX_REASONING = "complex_reasoning"
    RESEARCH_SYNTHESIS = "research_synthesis"
    WEATHER = "weather"
    PDF_GENERATION = "pdf_generation"
    VOICE_CONVERSATION = "voice_conversation"
    TECHNICAL_DOCUMENTATION = "technical_documentation"
    LARGE_PROJECT_IMPLEMENTATION = "large_project_implementation"


CODE_GEN_PATTERN = re.compile(
    r"\b(?:write|create|build|implement|generate|code|program|script|function|class|algorithm|"
    r"develop|refactor|modify|add|website|portfolio|dashboard|html|css|react|vite|"
    r"def |fn |public class|#include|import )\b|"
    r"```[a-zA-Z0-9_\-+]*\n",
    re.IGNORECASE,
)

CODE_REPAIR_PATTERN = re.compile(
    r"\b(?:debug|fix|repair|errors?|traceback|syntaxerror|nameerror|typeerror|assertionerror|"
    r"segmentation fault|panic|compile error|build error|failed test)\b",
    re.IGNORECASE,
)

REASONING_PATTERN = re.compile(
    r"\b(?:analyze|compare|contrast|derive|evaluate|explain|how does|what does|step by step|architecture|"
    r"tradeoffs|why does|mathematical proof|calculate|complexity)\b",
    re.IGNORECASE,
)

WEATHER_PATTERN = re.compile(
    r"\b(?:weather|temperature|forecast|rain|humidity|wind speed|celsius|fahrenheit)\b",
    re.IGNORECASE,
)

PDF_PATTERN = re.compile(
    r"\b(?:pdf|document|report|whitepaper|create a doc|generate a report)\b",
    re.IGNORECASE,
)

RESEARCH_PATTERN = re.compile(
    r"\b(?:latest|news|current|recent|today|yesterday|breakthrough|who is|what happened|"
    r"search for|look up|verify claims?)\b",
    re.IGNORECASE,
)

TECHNICAL_DOCS_PATTERN = re.compile(
    r"\b(?:api reference|documentation|docs|technical specification|rfc|protocol specification|whitepaper)\b",
    re.IGNORECASE,
)

LARGE_PROJECT_PATTERN = re.compile(
    r"\b(?:full project|entire project|complete codebase|multi-file|end to end implementation|"
    r"master implementation|full stack|system architecture|large project)\b",
    re.IGNORECASE,
)


class TaskClassifier:
    """Classifies user queries into distinct workload categories."""

    @staticmethod
    def classify(
        prompt: str,
        is_voice: bool = False,
        is_pdf: bool = False,
        has_code_error: bool = False,
    ) -> TaskType:
        """Classifies request in <0.5ms using compiled regex patterns."""
        if is_pdf:
            return TaskType.PDF_GENERATION

        if has_code_error:
            return TaskType.CODE_REPAIR

        if is_voice:
            return TaskType.VOICE_CONVERSATION

        if not prompt or not prompt.strip():
            return TaskType.GENERAL_CHAT

        text = prompt.strip()

        # Check for explicit PDF intent
        if PDF_PATTERN.search(text) and any(w in text.lower() for w in ["generate", "create", "make", "download"]):
            return TaskType.PDF_GENERATION

        # Check for weather
        if WEATHER_PATTERN.search(text):
            return TaskType.WEATHER

        # Check for explanation / conceptual queries before code generation
        if re.match(r"^(?:explain|what\s+does|what\s+is|how\s+does|why\s+does|summarize|describe)\b", text, re.I) and not any(
            v in text.lower() for v in ("create ", "build ", "implement ", "write ", "fix ", "debug ", "add ")
        ):
            return TaskType.COMPLEX_REASONING

        # Check for code repair
        if CODE_REPAIR_PATTERN.search(text):
            return TaskType.CODE_REPAIR

        # Check for code generation
        if CODE_GEN_PATTERN.search(text) and any(
            kw in text.lower()
            for kw in (
                "python", "c", "c++", "java", "javascript", "typescript", "rust", "go",
                "html", "css", "react", "vite", "website", "portfolio", "dashboard",
                "dark mode", "toggle", "bst", "sort", "algorithm", "function", "program",
                "system", "app", "application", "component", "script", "project",
            )
        ):
            return TaskType.CODE_GENERATION

        # Check for large project implementation
        if LARGE_PROJECT_PATTERN.search(text):
            return TaskType.LARGE_PROJECT_IMPLEMENTATION

        # Check for technical documentation
        if TECHNICAL_DOCS_PATTERN.search(text) and not PDF_PATTERN.search(text):
            return TaskType.TECHNICAL_DOCUMENTATION

        # Check for news / research
        if RESEARCH_PATTERN.search(text):
            return TaskType.RESEARCH_SYNTHESIS

        # Check for complex reasoning
        if REASONING_PATTERN.search(text):
            return TaskType.COMPLEX_REASONING

        return TaskType.GENERAL_CHAT


task_classifier = TaskClassifier()
