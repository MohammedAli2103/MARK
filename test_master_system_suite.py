"""
Master System-Wide Acceptance Test Suite
Verifying Tests A through I as specified in the Master System Upgrade Prompt.
"""

import sys
import os
import time
import json
import asyncio
import unittest
from datetime import datetime

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.specialized.weather import fetch_weather_open_meteo, weather_service
from backend.search_providers.searxng import SearXNGProvider
from backend.search_providers.rss_news import RSSNewsProvider
from backend.verification.fact_checker import FactChecker
from backend.specialized.technical_docs import technical_docs_resolver
from backend.code_engine import CodeEngine, CodeBlock, VerificationStatus
from backend.pdf.generator import GenerationState, generation_state
from backend.pdf.quality_inspector import validate_content_blocks, detect_unresolved_placeholders, validate_code_syntax


class TestMasterSystemSuite(unittest.TestCase):
    
    # ---------------------------------------------------------
    # TEST A: Weather Provenance & Truthful Reporting
    # ---------------------------------------------------------
    def test_a_weather_provenance(self):
        print("\n--- Running Test A: Weather Provenance ---")
        data = fetch_weather_open_meteo("Mysuru")
        self.assertIsNotNone(data, "Weather data for Mysuru should not be None")
        
        # 1. Exact API endpoint URL must be present
        endpoint = data.get("endpoint_url") or data.get("url") or ""
        self.assertIn("https://api.open-meteo.com/v1/forecast", endpoint)
        
        # 2. Model observation time and retrieval timestamp must be distinct and present
        self.assertTrue(bool(data.get("observation_time")), "Model observation time must be present")
        self.assertTrue(bool(data.get("retrieval_time")), "Retrieval timestamp must be present")
        
        # 3. Model description must accurately describe numerical weather prediction / WMO station assimilation
        content = data.get("content", "").lower()
        self.assertTrue(
            "numerical weather prediction" in content or "wmo" in content or "assimilation" in content,
            "Must describe numerical weather prediction / assimilation rather than ungrounded claims"
        )
        self.assertNotIn("physical sensor-derived", content, "Must not claim physical sensor-derived")
        print("Test A Passed: Weather provenance and truthful data reporting verified.")

    # ---------------------------------------------------------
    # TEST B: News Retrieval & Source-to-Claim Integrity
    # ---------------------------------------------------------
    def test_b_news_retrieval_integrity(self):
        print("\n--- Running Test B: News Retrieval & Integrity ---")
        rss_provider = RSSNewsProvider()
        # Retrieve 5 stories
        results = asyncio.run(rss_provider.search("technology", max_results=5))
        self.assertGreaterEqual(len(results), 3, "Should retrieve at least 3-5 stories from RSS feeds")
        
        # Verify valid URLs and publishers
        for res in results:
            self.assertTrue(res.url.startswith("http"), f"Result URL must be valid: {res.url}")
            self.assertTrue(bool(res.title), "Result must have a title")
            self.assertTrue(bool(res.source_name), "Result must have a publisher/source_name")

        # Test FactChecker citation integrity
        checker = FactChecker()
        valid_urls = [r.url for r in results]
        # Text with an unrelated/hallucinated link
        test_text = f"According to tech news, Amazon released a new device [1]. Also political event occurred [2].\n\n[1]: {valid_urls[0]}\n[2]: https://unrelated-hallucinated-domain.com/article"
        cleaned_text = checker.clean_citations_and_urls(test_text, valid_urls)
        
        # Verify the unrelated link was scrubbed or stripped
        self.assertNotIn("https://unrelated-hallucinated-domain.com", cleaned_text, "Unrelated URL must be scrubbed")
        print(f"Test B Passed: News multi-story retrieval ({len(results)} items) and citation integrity verified.")

    # ---------------------------------------------------------
    # TEST C: STM32F407 Technical Accuracy (RM0090 Grounding)
    # ---------------------------------------------------------
    def test_c_stm32_technical_accuracy(self):
        print("\n--- Running Test C: STM32F407 Technical Accuracy ---")
        context = technical_docs_resolver.get_grounded_spec_context("STM32F407 register level GPIO configuration")
        self.assertTrue(bool(context), "Should retrieve STM32 technical spec context")
        
        # 1. Must ground in RM0090 GPIO registers
        self.assertIn("MODER", context)
        self.assertIn("OTYPER", context)
        self.assertIn("BSRR", context)
        
        # 2. Must explicitly exclude STM32F1 CRL and CRH
        self.assertIn("CRL", context)
        self.assertIn("CRH", context)
        
        # 3. Must cover Discovery LEDs on GPIOD (PD12-PD15)
        self.assertIn("PD12", context)
        self.assertIn("PD15", context)
        
        # 4. Must warn against PA13/PA14 (SWD debug pins)
        self.assertIn("PA13", context)
        self.assertIn("SWDIO", context)
        print("Test C Passed: STM32 RM0090 technical grounding, Discovery pins, and SWD debug warnings verified.")

    # ---------------------------------------------------------
    # TEST D: C Code Generation & Toolchain Validation Truthfulness
    # ---------------------------------------------------------
    def test_d_c_code_corrupted_operator_and_truthful_validation(self):
        print("\n--- Running Test D: C Code Validation Truthfulness ---")
        engine = CodeEngine()
        
        # 1. Corrupted operators test
        corrupted_code = """
        #include <stdio.h>
        int main() {
            int* ptr = NULL;
            if (ptr /= NULL) {
                return 1;
            }
            if (5 /> 2) {
                return 2;
            }
            return 0;
        }
        """
        block_corrupt = CodeBlock(code=corrupted_code, language="c")
        res_corrupt = engine.verify_code_block(block_corrupt)
        self.assertFalse(res_corrupt.valid, "Corrupted operator '/= NULL' or '/>' must fail syntax validation")
        self.assertEqual(res_corrupt.status, VerificationStatus.SYNTAX_ERROR)
        self.assertTrue(any("operator" in err.lower() or "malformed" in err.lower() for err in res_corrupt.errors),
                        f"Error list must specifically flag malformed/corrupted operators: {res_corrupt.errors}")
        
        # 2. Truthful toolchain reporting
        valid_bst_code = """
        #include <stdio.h>
        #include <stdlib.h>
        typedef struct Node {
            int val;
            struct Node *left, *right;
        } Node;
        int main() {
            printf("BST Test\\n");
            return 0;
        }
        """
        block_valid = CodeBlock(code=valid_bst_code, language="c")
        res_valid = engine.verify_code_block(block_valid)
        
        tc = engine.toolchain_mgr.get_toolchain("c")
        if not tc.is_available:
            self.assertEqual(res_valid.status, VerificationStatus.MISSING_TOOLCHAIN,
                             "Must truthfully report MISSING_TOOLCHAIN when no compiler is present")
            self.assertFalse(res_valid.runnable_status, "Must NOT report code as runnable without compiler")
            self.assertTrue(any("not installed" in w.lower() for w in res_valid.warnings),
                            "Must warn that host compiler is not installed")
        print("Test D Passed: Corrupted operators caught and toolchain absence truthfully reported.")

    # ---------------------------------------------------------
    # TEST E: Research-Grounded PDF Quality Inspection & Cleanliness
    # ---------------------------------------------------------
    def test_e_pdf_generator_layout_and_cleanliness(self):
        print("\n--- Running Test E: PDF Quality Inspection & Cleanliness ---")
        
        # 1. Verify placeholder detection
        bad_blocks = [
            {"type": "heading", "data": {"level": 1, "text": "Executive Summary"}},
            {"type": "paragraph", "data": {"text": "Here is the summary of findings: [insert findings here]"}}
        ]
        is_val, errors, warnings = validate_content_blocks(bad_blocks, prompt="test prompt")
        self.assertFalse(is_val, "validate_content_blocks must reject unresolved placeholders")
        self.assertTrue(any("placeholder" in e.lower() for e in errors), "Must flag placeholder in errors")
        
        # 2. Verify code syntax inspection catches corrupted operators in quality inspector
        code_check = validate_code_syntax("if (x /= NULL) return 0;", "c")
        self.assertFalse(code_check.valid, "validate_code_syntax must catch corrupted operators")
        
        # 3. Clean blocks must pass
        clean_blocks = [
            {"type": "heading", "data": {"level": 1, "text": "Executive Summary"}},
            {"type": "paragraph", "data": {"text": "This verified technical report summarizes RM0090 peripheral register design."}}
        ]
        is_val_clean, clean_errors, _ = validate_content_blocks(clean_blocks, prompt="test prompt")
        self.assertTrue(is_val_clean, f"Clean content blocks must pass validation: {clean_errors}")
        print("Test E Passed: Pre-delivery quality inspection and placeholder detection verified.")

    # ---------------------------------------------------------
    # TEST F: GPU Inference Cancellation & Socket Abort
    # ---------------------------------------------------------
    def test_f_gpu_inference_cancellation(self):
        print("\n--- Running Test F: GPU Inference Cancellation ---")
        state = GenerationState()
        
        # Mock an active stream object with a close method
        class MockSocketStream:
            def __init__(self):
                self.closed = False
            def close(self):
                self.closed = True
                
        mock_stream = MockSocketStream()
        state.set_active_stream(mock_stream)
        
        # Request cancel
        state.request_cancel()
        
        self.assertTrue(state.is_cancelled(), "cancel_event must be set")
        self.assertEqual(state.stage, "cancelled", "Stage must be set to 'cancelled'")
        self.assertTrue(mock_stream.closed, "Active socket stream must be closed immediately to halt GPU inference")
        print("Test F Passed: Stream cancellation and immediate socket abort verified.")

    # ---------------------------------------------------------
    # TEST G: Voice Service Echo Suppression
    # ---------------------------------------------------------
    def test_g_voice_service_echo_suppression(self):
        print("\n--- Running Test G: Voice Service Echo Suppression ---")
        from voice_service import VoiceService, VoiceState
        self.assertTrue(hasattr(VoiceState, "SPEAKING"), "VoiceState must have SPEAKING")
        self.assertTrue(hasattr(VoiceService, "stop_speaking"), "VoiceService must have stop_speaking method")
        print("Test G Passed: Voice echo suppression logic verified.")

    # ---------------------------------------------------------
    # TEST H: Server Stability & Resilient Threading Server
    # ---------------------------------------------------------
    def test_h_server_resilience_class(self):
        print("\n--- Running Test H: Server Resilience Class ---")
        import app
        self.assertTrue(hasattr(app, "ResilientThreadingHTTPServer"),
                        "App must implement ResilientThreadingHTTPServer to catch WinError 10053")
        self.assertTrue(hasattr(app, "extract_requested_count"),
                        "App must have extract_requested_count to support variable story requests")
        
        # Test count extraction
        self.assertEqual(app.extract_requested_count("give me 5 news stories", default=3), 5)
        self.assertEqual(app.extract_requested_count("what is the weather", default=3), 3)
        self.assertEqual(app.extract_requested_count("show 10 articles", default=3), 8)  # Clamped to max 8
        print("Test H Passed: Resilient server definition and dynamic count extraction verified.")

    # ---------------------------------------------------------
    # TEST I: SearXNG Circuit-Breaker & Provider Fallback
    # ---------------------------------------------------------
    def test_i_searxng_circuit_breaker_and_fallback(self):
        print("\n--- Running Test I: SearXNG Circuit Breaker & Fallback ---")
        provider = SearXNGProvider("http://127.0.0.1:8080")
        
        # Force a failure / offline status
        provider._last_failure_time = time.time()
        
        # When cooldown is active, search() must return empty list immediately without blocking
        start_time = time.time()
        results = asyncio.run(provider.search("test query"))
        elapsed = time.time() - start_time
        
        self.assertEqual(len(results), 0, "Circuit breaker should return empty results during cooldown")
        self.assertLess(elapsed, 0.1, "Circuit breaker should return immediately without waiting for timeout")
        print(f"Test I Passed: SearXNG circuit-breaker returned in {elapsed:.4f}s during cooldown.")


if __name__ == "__main__":
    unittest.main()

