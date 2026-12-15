"""
Comprehensive Test Suite for Mark's Live Web Search & Scraping Pipeline.
Verifies:
1. Search Provider Integration (Async & Sync duckduckgo-search with fallback)
2. Web Scraper HTML Cleaning & Ad/Nav/Script Stripping
3. Strict 2,000-Token Safeguard & Truncation Preservation Logic
4. Deterministic Web Search Intent Detection & Query Extraction
5. XML Context Formatting (<web_search_results>) & Injection into Prompt
6. End-to-End Search, Scrape, and Grounding Pipeline Execution
7. System Prompt Citation Directives Verification
"""

import asyncio
import os
import re
import sys
import unittest
from pathlib import Path

# Add project root to sys.path
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backend.web_search import (
    search_web,
    search_web_sync,
    execute_web_pipeline,
    execute_web_pipeline_sync,
    _clean_ddg_url,
)
from backend.web_scraper import (
    clean_html_to_text,
    truncate_web_text,
    estimate_tokens,
    scrape_url,
    scrape_url_sync,
    scrape_multiple_urls,
    scrape_multiple_urls_sync,
    MAX_SCRAPED_TOKENS_PER_URL,
    CHARS_PER_TOKEN,
)
from backend.engine import (
    detect_web_search_intent,
    extract_web_search_query,
    build_web_search_context,
    inject_web_context,
)
from app import SYSTEM_PROMPT


class TestWebSearchIntegration(unittest.TestCase):
    """Verifies backend/web_search.py search queries and URL extraction."""

    def test_clean_ddg_url_unwraps_target(self):
        wrapped = "https://duckduckgo.com/l/?kh=-1&uddg=https%3A%2F%2Fdocs.python.org%2F3%2F"
        unwrapped = _clean_ddg_url(wrapped)
        self.assertEqual(unwrapped, "https://docs.python.org/3/")

    def test_clean_ddg_url_leaves_normal_url_intact(self):
        direct = "https://www.wikipedia.org"
        self.assertEqual(_clean_ddg_url(direct), direct)

    def test_search_web_sync_returns_valid_results(self):
        results = search_web_sync("Python programming language", max_results=3)
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0, "Search should return at least one result")
        first = results[0]
        self.assertIn("title", first)
        self.assertIn("url", first)
        self.assertIn("snippet", first)
        self.assertTrue(first["url"].startswith("http"))
        self.assertGreater(len(first["title"]), 0)

    def test_search_web_async(self):
        async def _run():
            res = await search_web("NASA Artemis program", max_results=2)
            self.assertIsInstance(res, list)
            self.assertGreater(len(res), 0)
            self.assertIn("url", res[0])
            self.assertTrue(res[0]["url"].startswith("http"))

        asyncio.run(_run())

    def test_search_empty_query_returns_empty_list(self):
        res = search_web_sync("   ")
        self.assertEqual(res, [])


class TestWebScraperAndCleaning(unittest.TestCase):
    """Verifies HTML cleaning, boilerplate stripping, and token safeguards."""

    def setUp(self):
        self.sample_html = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Quantum Computing Breakthrough</title>
            <style>
                body { background: #000; color: #fff; }
                .nav { display: flex; }
            </style>
            <script>
                console.log("Analytics tracker running");
            </script>
        </head>
        <body>
            <header>
                <nav class="navbar">
                    <a href="/">Home</a>
                    <a href="/news">News</a>
                    <a href="/contact">Contact</a>
                </nav>
            </header>
            <div class="cookie-banner" id="cookie-consent">
                Please accept our cookies to continue reading.
                <button>Accept All</button>
            </div>
            <div class="sidebar ad_wrapper">
                <h3>Sponsored Ads</h3>
                <p>Buy cloud servers now at 50% discount!</p>
            </div>
            <main>
                <article>
                    <h1>Superconducting Qubits Reach New Coherence Milestone</h1>
                    <p class="byline">By Dr. Jane Doe | Published November 2026</p>
                    <p>Physicists have achieved a tenfold improvement in quantum coherence times using superconducting circuits.</p>
                    <div class="ad-container">
                        <span>Advertisement</span>
                    </div>
                    <p>This breakthrough paves the way for fault-tolerant logical qubits capable of executing deep quantum algorithms.</p>
                </article>
            </main>
            <footer>
                <p>&copy; 2026 Quantum Tech Media. All rights reserved.</p>
                <a href="/privacy">Privacy Policy</a>
            </footer>
            <script>
                window.dataLayer = window.dataLayer || [];
            </script>
        </body>
        </html>
        """

    def test_clean_html_strips_scripts_styles_and_nav(self):
        cleaned = clean_html_to_text(self.sample_html)
        self.assertNotIn("Analytics tracker", cleaned)
        self.assertNotIn("dataLayer", cleaned)
        self.assertNotIn("background: #000", cleaned)
        self.assertNotIn("Home", cleaned)
        self.assertNotIn("Privacy Policy", cleaned)
        self.assertNotIn("&copy;", cleaned)

    def test_clean_html_strips_cookie_banners_and_ads(self):
        cleaned = clean_html_to_text(self.sample_html)
        self.assertNotIn("Please accept our cookies", cleaned)
        self.assertNotIn("Buy cloud servers now", cleaned)
        self.assertNotIn("Sponsored Ads", cleaned)
        self.assertNotIn("Advertisement", cleaned)

    def test_clean_html_preserves_core_article_prose(self):
        cleaned = clean_html_to_text(self.sample_html)
        self.assertIn("Superconducting Qubits Reach New Coherence Milestone", cleaned)
        self.assertIn("Physicists have achieved a tenfold improvement", cleaned)
        self.assertIn("fault-tolerant logical qubits", cleaned)

    def test_token_safeguard_under_limit(self):
        short_prose = "This is a short article explaining distributed computing principles."
        bounded, was_truncated = truncate_web_text(short_prose, max_tokens=2000)
        self.assertFalse(was_truncated)
        self.assertEqual(bounded, short_prose)

    def test_token_safeguard_strict_2000_token_truncation(self):
        # 2,000 tokens * 4 chars/token = 8,000 characters
        # Generate 25,000 characters of text (>6,000 tokens)
        long_paragraph = (
            "Section Header: Autonomous Agentic Architecture. "
            "Continuous reinforcement learning and self-correcting inference pipelines "
            "allow modern intelligent systems to maintain context boundaries and avoid buffer overflow. "
        )
        massive_text = (long_paragraph * 150) + "Final Conclusion: System verified operational."
        self.assertGreater(len(massive_text), 20000)

        bounded, was_truncated = truncate_web_text(massive_text, max_tokens=2000)

        self.assertTrue(was_truncated, "Long text must be flagged as truncated")
        self.assertIn("Notice:", bounded, "Notice banner must be present in truncated output")
        self.assertIn("characters omitted to preserve 2,000 token limit", bounded)

        # Check total estimated tokens of bounded text
        est_tokens = estimate_tokens(bounded)
        # Bounded characters should not exceed ~8,000 chars plus notice banner
        self.assertLessEqual(est_tokens, 2050, "Bounded tokens must respect the 2,000 token limit")

        # Head and tail preservation check:
        # Head intro and final conclusion should be preserved
        self.assertTrue(bounded.startswith("Section Header: Autonomous Agentic Architecture"))
        self.assertTrue(bounded.endswith("Final Conclusion: System verified operational."))

    def test_scrape_live_url_sync(self):
        res = scrape_url_sync("https://docs.python.org/3/")
        self.assertTrue(res["success"], f"Failed to scrape python docs: {res.get('error')}")
        self.assertGreater(len(res["text"]), 100)
        self.assertIsInstance(res["tokens"], int)
        self.assertIsInstance(res["truncated"], bool)


class TestIntentRoutingAndContextInjection(unittest.TestCase):
    """Verifies Intent Router detection, query extraction, and XML context generation."""

    def test_intent_detection_positive_cases(self):
        positive_queries = [
            "search the web for latest Mars rover discoveries",
            "Hey Mark, please search the web for quantum supremacy",
            "look up the current stock price of Nvidia",
            "can you look up recent news on fusion energy?",
            "what is the latest news regarding SpaceX Starship launch?",
            "what's happening in global renewable energy today?",
            "search online for James Webb telescope images",
            "what is the latest updates on Python 3.14?",
            "recent events in artificial intelligence 2026",
            "google for recent breakthroughs in room temperature superconductors",
        ]
        for q in positive_queries:
            is_search, extracted = detect_web_search_intent(q)
            self.assertTrue(is_search, f"Failed to detect search intent in: {q!r}")
            self.assertIsNotNone(extracted, f"Failed to extract query from: {q!r}")
            self.assertGreater(len(extracted), 0)

    def test_intent_detection_negative_cases(self):
        negative_queries = [
            "Write a Python function to reverse a linked list",
            "How do I sort a list in ascending order?",
            "Explain the difference between a mutex and a semaphore",
            "Create a PDF about deep neural networks",
            "Generate a PDF summary of our discussion",
            "Stop listening",
            "Clear conversation history",
            "Hello Mark, how are you feeling today?",
            "In this attached document, what is the main conclusion?",
        ]
        for q in negative_queries:
            is_search, extracted = detect_web_search_intent(q)
            self.assertFalse(is_search, f"False positive search intent detected in: {q!r}")

    def test_query_extraction_cleans_conversational_fluff(self):
        cases = [
            ("Hey Mark, please search the web for latest AI news", "latest AI news"),
            ("Can you search online for James Webb discoveries?", "James Webb discoveries"),
            ("look up quantum computing breakthroughs", "quantum computing breakthroughs"),
            ("Mark, look up on the web for Nvidia stock price", "Nvidia stock price"),
        ]
        for raw, expected in cases:
            cleaned = extract_web_search_query(raw)
            self.assertEqual(cleaned.lower(), expected.lower())

    def test_build_web_search_context_xml_structure(self):
        results = [
            {
                "url": "https://example.com/artemis",
                "title": "NASA Artemis Mission Updates",
                "snippet": "Artemis III prepares for lunar south pole landing.",
                "content": "Full article: Artemis III will land astronauts near the lunar south pole in late 2026.",
                "truncated": False,
            },
            {
                "url": "https://example.com/quantum",
                "title": "Quantum Supremacy",
                "snippet": "New 1,000 qubit processor demonstrated.",
                "content": "Full article: Researchers unveil scalable architecture.",
                "truncated": True,
            },
        ]
        xml_block = build_web_search_context(results, query="NASA Artemis")
        self.assertIn('<web_search_results query="NASA Artemis">', xml_block)
        self.assertIn('</web_search_results>', xml_block)
        self.assertIn('<result index="1" url="https://example.com/artemis">', xml_block)
        self.assertIn('<result index="2" url="https://example.com/quantum" truncated="true">', xml_block)
        self.assertIn('<title>NASA Artemis Mission Updates</title>', xml_block)
        self.assertIn('<snippet>Artemis III prepares for lunar south pole landing.</snippet>', xml_block)
        self.assertIn('Artemis III will land astronauts', xml_block)

    def test_inject_web_context_prepends_xml(self):
        results = [
            {
                "url": "https://example.com/test",
                "title": "Test Title",
                "snippet": "Test snippet",
                "content": "Test content",
                "truncated": False,
            }
        ]
        user_prompt = "What are the latest updates?"
        injected = inject_web_context(user_prompt, results, query="latest updates")
        self.assertTrue(injected.startswith("<web_search_results"))
        self.assertTrue(injected.endswith("User Prompt:\nWhat are the latest updates?"))

    def test_inject_web_context_returns_original_if_no_results(self):
        user_prompt = "Hello there"
        injected = inject_web_context(user_prompt, [])
        self.assertEqual(injected, user_prompt)


class TestEndToEndWebPipeline(unittest.TestCase):
    """Verifies full execution of search -> scrape -> context preparation."""

    def test_execute_web_pipeline_sync(self):
        pipeline_results = execute_web_pipeline_sync("Python release cycle", max_results=2)
        self.assertIsInstance(pipeline_results, list)
        self.assertGreater(len(pipeline_results), 0)

        for item in pipeline_results:
            self.assertIn("title", item)
            self.assertIn("url", item)
            self.assertIn("snippet", item)
            self.assertIn("content", item)
            self.assertIn("tokens", item)
            self.assertIn("truncated", item)
            self.assertLessEqual(item["tokens"], 2050, "Tokens must obey safeguard limit")

    def test_system_prompt_instructs_source_citation(self):
        self.assertIn("<web_search_results>", SYSTEM_PROMPT)
        self.assertIn("cite these sources", SYSTEM_PROMPT.lower())
        self.assertIn("markdown", SYSTEM_PROMPT.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
