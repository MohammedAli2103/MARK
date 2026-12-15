"""
================================================================================
MARK ASSISTANT — HUD INTERACTION LOOP INTEGRATION SCRIPT
================================================================================
Module: example_mark_integration.py
Purpose: Asynchronous command handler and dynamic prompt parser for Mark's HUD.
         Consumes the chunked PDF generation stream and pushes real-time
         telemetry updates directly to Mark's futuristic HUD interface.
================================================================================
"""

import asyncio
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple, Union

# Import Mark's Chunked PDF Generation Engine
from pdf_generator import (
    CommandResult,
    GenerationProgress,
    WeasyPrintDependencyError,
    extract_topic_and_doc_type,
    generate_pdf_document_stream,
    handle_mark_command as _engine_handle_mark_command,
)


class MarkHUDController:
    """Simulates Mark's futuristic HUD interface and visual state manager."""

    def __init__(self, assistant_name: str = "Mark"):
        self.assistant_name = assistant_name

    def display_hud_status(self, message: str, level: str = "INFO") -> None:
        """Emits real-time visual telemetries to Mark's futuristic HUD."""
        tags = {
            "INFO": "[MARK // HUD STATUS]",
            "SUCCESS": "[MARK // HUD COMPLETE]",
            "WARNING": "[MARK // HUD ALERT]",
            "ERROR": "[MARK // HUD FAILURE]",
        }
        prefix = tags.get(level, "[MARK // HUD]")
        print(f"{prefix} {message}")


async def handle_mark_command(
    user_command: str,
    hud: Optional[MarkHUDController] = None,
) -> CommandResult:
    """
    Main asynchronous handler for Mark's interaction loop.
    Accepts ANY raw user prompt, delegates to the chunked PDF generation pipeline,
    and streams live status updates to the HUD display.

    :param user_command: The natural language request (e.g. "C++ Memory Management and Pointers").
    :param hud: Optional Mark HUD controller instance.
    :return: CommandResult payload containing the reply string, file path, and artifact.
    """
    if hud is None:
        hud = MarkHUDController(assistant_name="Mark")

    hud.display_hud_status(
        f"Processing command: '{user_command}'...",
        level="INFO",
    )

    return await _engine_handle_mark_command(user_command=user_command, hud=hud)


# Alias for backward-compatibility with earlier loop references
handle_user_command = handle_mark_command


# ==============================================================================
# DEMO EXECUTION
# ==============================================================================

async def main():
    hud = MarkHUDController(assistant_name="Mark")

    test_queries = [
        "C++ Memory Management and Pointers",
        "generate a cheat sheet for Docker networking and volumes",
        "Explain Game Engine Architecture and Pathfinding Algorithms",
    ]

    print("\n=======================================================")
    print("MARK DYNAMIC COMMAND PARSER & HUD LIVE STREAM TEST")
    print("=======================================================\n")
    for q in test_queries:
        topic, doc_type = extract_topic_and_doc_type(q)
        print(f"QUERY:    \"{q}\"")
        print(f"PARSED -> Topic: \"{topic}\" | Document Type: \"{doc_type}\"\n")


if __name__ == "__main__":
    asyncio.run(main())
