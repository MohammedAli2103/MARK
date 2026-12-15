"""
Official Documentation & API Reference Cross-Checker for Mark.
Verifies hardware registers, standard library functions, and framework API signatures
against authoritative technical references (ST RM0090, ISO C, cppreference, python.org, MDN).
"""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from backend.specialized.technical_docs import technical_docs_resolver

logger = logging.getLogger("Mark.DocVerifier")

# Curated registry of authoritative references by language / framework
OFFICIAL_REFERENCES: Dict[str, Dict[str, Any]] = {
    "c": {
        "title": "ISO/IEC 9899 C Standard & STMicroelectronics RM0090",
        "url": "https://www.st.com/resource/en/reference_manual/rm0090.pdf",
        "official_domains": ["st.com", "en.cppreference.com", "open-std.org"],
    },
    "cpp": {
        "title": "ISO/IEC 14882 C++ Standard Library Reference",
        "url": "https://en.cppreference.com/w/cpp",
        "official_domains": ["en.cppreference.com", "isocpp.org"],
    },
    "python": {
        "title": "Python 3 Standard Library Documentation",
        "url": "https://docs.python.org/3/library/",
        "official_domains": ["docs.python.org", "pypi.org"],
    },
    "javascript": {
        "title": "MDN Web Docs (JavaScript Reference)",
        "url": "https://developer.mozilla.org/en-US/docs/Web/JavaScript",
        "official_domains": ["developer.mozilla.org", "nodejs.org"],
    },
    "java": {
        "title": "Oracle Java SE 21 / 27 API Specification",
        "url": "https://docs.oracle.com/en/java/javase/",
        "official_domains": ["docs.oracle.com", "openjdk.org"],
    },
}


class DocVerifier:
    """Cross-checks generated code against official documentation and hardware specifications."""

    def cross_check(self, code: str, language: str) -> Tuple[bool, List[Dict[str, str]], List[str]]:
        """
        Cross-checks code constructs against authoritative specifications.
        Returns:
            is_consistent (bool): True if no known invalid or conflicting APIs detected.
            references (List[Dict[str, str]]): List of verified documentation links.
            findings (List[str]): List of warnings or conflicting API notices.
        """
        lang = (language or "").lower()
        references: List[Dict[str, str]] = []
        findings: List[str] = []
        is_consistent = True

        # 1. Embedded STM32 Hardware Specifications Check (RM0090 Grounding)
        if "stm32" in code.lower() or any(k in code for k in ("GPIO_TypeDef", "RCC->AHB", "HAL_GPIO_")):
            spec_context = technical_docs_resolver.get_grounded_spec_context("STM32F407 register level GPIO configuration")
            references.append({
                "title": "STMicroelectronics RM0090 Reference Manual (STM32F405/407)",
                "url": "https://www.st.com/resource/en/reference_manual/rm0090.pdf",
                "authority": "Manufacturer Reference Manual",
            })

            # Check for hallucinated STM32F1 registers (CRL / CRH) on STM32F4
            if re.search(r"\b(?:CRL|CRH)\b", code):
                findings.append(
                    "CONTRADICTION DETECTED: Code references CRL/CRH registers. "
                    "According to ST RM0090 Section 8.4, GPIOx_CRL and GPIOx_CRH exist ONLY in older STM32F1 parts. "
                    "STM32F4 utilizes MODER, OTYPER, and OSPEEDR."
                )
                is_consistent = False

            # Check for BSRR incorrect values (e.g. writing 2 or checking status)
            if re.search(r"BSRR\s*=\s*2\b", code):
                findings.append(
                    "INVALID REGISTER ACCESS: Code attempts writing 2 to BSRR. "
                    "According to RM0090, BSRR is a 32-bit atomic bit-set/reset register (bits 0-15 set, bits 16-31 reset by writing 1). Writing 0 or other values has no action."
                )
                is_consistent = False

            # Check for SWDIO / SWCLK debug pin misuse (PA13 / PA14)
            if re.search(r"\bPA13\b|\bPA14\b|\bGPIO_PIN_13\b.*GPIOA|\bGPIO_PIN_14\b.*GPIOA", code):
                findings.append(
                    "DEBUG HARDWARE WARNING: Code configures PA13/PA14. According to RM0090, "
                    "PA13 is SWDIO and PA14 is SWCLK (Serial Wire Debug). Configuring them as general GPIOs severs hardware debug connection."
                )

        # 2. General Language Reference Attachment
        ref_meta = OFFICIAL_REFERENCES.get(lang)
        if ref_meta:
            references.append({
                "title": ref_meta["title"],
                "url": ref_meta["url"],
                "authority": "Language Specification",
            })

        # 3. Python Outdated / Deprecated API Check
        if lang == "python":
            if re.search(r"\basyncio\.get_event_loop\s*\(\s*\)", code):
                findings.append("Notice: 'asyncio.get_event_loop()' is deprecated in Python 3.10+; use 'asyncio.get_running_loop()' or 'asyncio.run()'.")

        return is_consistent, references, findings


# Global singleton instance
doc_verifier = DocVerifier()
