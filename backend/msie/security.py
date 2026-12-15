"""
Mark Self-Improvement Engine (MSIE) — Security & Secret Redactor.

Ensures no private credentials, API keys, passwords, bearer tokens,
or sensitive environment secrets are ever transmitted to external APIs.
"""

import re
from typing import Tuple, List, Dict, Any


class SecretRedactor:
    """Detects and redacts sensitive credentials and secrets from text before transmission."""

    REDACTION_PATTERNS = [
        # Groq API Keys
        (re.compile(r"gsk_[a-zA-Z0-9]{20,}", re.IGNORECASE), "[REDACTED_GROQ_KEY]"),
        # OpenAI API Keys
        (re.compile(r"sk-(?:proj-)?[a-zA-Z0-9_-]{20,}", re.IGNORECASE), "[REDACTED_OPENAI_KEY]"),
        # GitHub Personal Access Tokens
        (re.compile(r"gh[pousr]_[a-zA-Z0-9]{36,}", re.IGNORECASE), "[REDACTED_GITHUB_TOKEN]"),
        (re.compile(r"github_pat_[a-zA-Z0-9_]{30,}", re.IGNORECASE), "[REDACTED_GITHUB_TOKEN]"),
        # AWS Access Keys
        (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
        # Slack Tokens
        (re.compile(r"xox[baprs]-[0-9a-zA-Z]{10,48}", re.IGNORECASE), "[REDACTED_SLACK_TOKEN]"),
        # Private Keys (RSA, EC, DSA, OPENSSH)
        (
            re.compile(r"-----BEGIN [A-Z ]+ PRIVATE KEY-----[\s\S]+?-----END [A-Z ]+ PRIVATE KEY-----"),
            "[REDACTED_PRIVATE_KEY]",
        ),
        # Authorization Bearer Tokens
        (re.compile(r"(?i)\bBearer\s+[a-zA-Z0-9_\-\.]{15,}\b"), "Bearer [REDACTED_BEARER_TOKEN]"),
        # Generic Secret / Password Assignments in JSON or Key-Value formats
        (
            re.compile(
                r"""(?i)(["']?(?:api[_-]?key|secret|password|passwd|auth[_-]?token|access[_-]?token)["']?\s*[:=]\s*["']?)([^"'\s\r\n,;]{6,})(["']?)"""
            ),
            r"\1[REDACTED_SECRET]\3",
        ),
        # Database Connection Strings with Credentials (postgres, mysql, mongodb)
        (
            re.compile(r"(?i)(postgres|mysql|mongodb|redis)://([^:@\s]+):([^@\s]+)@"),
            r"\1://\2:[REDACTED_PASSWORD]@",
        ),
    ]

    @classmethod
    def redact(cls, text: str) -> Tuple[str, int]:
        """
        Sanitizes text by replacing any discovered credentials with redaction markers.
        Returns: (sanitized_text, count_of_redactions)
        """
        if not text or not isinstance(text, str):
            return text or "", 0

        clean_text = text
        total_redactions = 0

        for pattern, replacement in cls.REDACTION_PATTERNS:
            matches = list(pattern.finditer(clean_text))
            if matches:
                total_redactions += len(matches)
                clean_text = pattern.sub(replacement, clean_text)

        return clean_text, total_redactions

    @classmethod
    def contains_secrets(cls, text: str) -> bool:
        """Quick check if text contains detectable sensitive secrets."""
        if not text:
            return False
        for pattern, _ in cls.REDACTION_PATTERNS:
            if pattern.search(text):
                return True
        return False


def redact_sensitive_content(text: str) -> Tuple[str, int]:
    """Helper functional wrapper for SecretRedactor."""
    return SecretRedactor.redact(text)
