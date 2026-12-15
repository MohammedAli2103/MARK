"""
Mark Code Verification & Engineering System.
Comprehensive code execution, static analysis, Judge0 online compilation,
automated testing, AI repair, and immutable artifact verification engine.
"""

from backend.code_engine.models import (
    CodeArtifact,
    CodeBlock,
    TestCase,
    TestResult,
    VerificationJob,
    VerificationResult,
    VerificationStatus,
)
from backend.code_engine.sandbox import SecuritySandbox
from backend.code_engine.toolchain import ToolchainInfo, ToolchainManager
from backend.code_engine.artifact_store import CodeArtifactStore, code_artifact_store
from backend.code_engine.judge0 import Judge0Client, judge0_client
from backend.code_engine.local_executor import LocalExecutor, local_executor
from backend.code_engine.static_analyzer import StaticAnalyzer, static_analyzer
from backend.code_engine.doc_verifier import DocVerifier, doc_verifier
from backend.code_engine.test_runner import TestRunner, test_runner
from backend.code_engine.classifier import DiagnosticReport, ErrorClassifier, error_classifier
from backend.code_engine.repair import RepairCoordinator, repair_coordinator
from backend.code_engine.orchestrator import CodeVerificationEngine, code_verification_engine
from backend.code_engine.engine import CodeEngine, code_engine

__all__ = [
    "CodeArtifact",
    "CodeBlock",
    "TestCase",
    "TestResult",
    "VerificationJob",
    "VerificationResult",
    "VerificationStatus",
    "SecuritySandbox",
    "ToolchainInfo",
    "ToolchainManager",
    "CodeArtifactStore",
    "code_artifact_store",
    "Judge0Client",
    "judge0_client",
    "LocalExecutor",
    "local_executor",
    "StaticAnalyzer",
    "static_analyzer",
    "DocVerifier",
    "doc_verifier",
    "TestRunner",
    "test_runner",
    "DiagnosticReport",
    "ErrorClassifier",
    "error_classifier",
    "RepairCoordinator",
    "repair_coordinator",
    "CodeVerificationEngine",
    "code_verification_engine",
    "CodeEngine",
    "code_engine",
]
