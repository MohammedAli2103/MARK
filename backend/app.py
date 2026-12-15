"""
Mark Backend Application Entrypoint & Ingestion Module.
Provides the HTTP handler, upload ingestion endpoints, and chat loop integration.
"""

import sys
from pathlib import Path

# Ensure root directory is on sys.path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app import (
    MarkHandler,
    PORT,
    HOST,
    MODEL,
    upload_manager,
    parse_multipart_upload,
    document_parser,
    inject_document_context,
    process_attached_files,
    internal_chat,
    verify_and_enrich_chat_response,
    commit_conversation_turn,
    voice_service,
    detect_web_search_intent,
    inject_web_context,
    execute_web_pipeline_sync,
)

__all__ = [
    "MarkHandler",
    "PORT",
    "HOST",
    "MODEL",
    "upload_manager",
    "parse_multipart_upload",
    "document_parser",
    "inject_document_context",
    "process_attached_files",
    "internal_chat",
    "verify_and_enrich_chat_response",
    "commit_conversation_turn",
    "voice_service",
    "detect_web_search_intent",
    "inject_web_context",
    "execute_web_pipeline_sync",
]

