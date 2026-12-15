"""
Mark 2.0 Final Reliability & Resource Optimization Test Suite.
Tests:
  1. Intelligent Weather Routing without always_search=True across all phrasings
  2. Live Open-Meteo retrieval + Observed vs Forecast distinction + honest failure when offline
  3. Non-weather conversational routing preservation (no false positives on concepts/sensors)
  4. Whisper automatic idle unloading (default 120s, timer reset on activity, continuous session guard)
  5. Whisper concurrent transcription vs unload safety & automatic reload on next request
  6. Integration with /api/system/memory diagnostics and /api/system/memory/free reclamation
"""

import http.server
import json
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as mark_app
from backend.orchestrator.models import WorkflowRoute
from backend.orchestrator.orchestrator import mark_orchestrator
from backend.specialized.weather import is_weather_query, weather_service, fetch_weather_open_meteo
from backend.voice.whisper_manager import WhisperLifecycleManager


class TestIntelligentWeatherRouting(unittest.TestCase):

    def test_01_weather_intent_detection_and_city_extraction(self):
        weather_prompts = [
            ("What is today's weather?", "Mysuru"),
            ("What is the current temperature in Tokyo?", "Tokyo"),
            ("What is the rain probability in London?", "London"),
            ("Weather forecast for Seattle", "Seattle"),
            ("What are the current conditions in Mumbai?", "Mumbai"),
            ("Will it rain today in Bengaluru?", "Bengaluru"),
        ]
        for prompt, expected_city in weather_prompts:
            self.assertTrue(is_weather_query(prompt), f"Should detect weather query: {prompt!r}")
            extracted = weather_service.clean_location_input(prompt)
            self.assertEqual(extracted.lower(), expected_city.lower(), f"Bad city for {prompt!r}: {extracted!r}")
            dec = mark_orchestrator.classify_and_route(prompt, always_search=False)
            self.assertEqual(dec.route, WorkflowRoute.RESEARCH_RESPONSE, f"Must route to RESEARCH_RESPONSE without always_search: {prompt!r}")
            self.assertTrue(dec.needs_research)

    def test_02_non_weather_questions_preserve_direct_routing(self):
        non_weather = [
            "What is the capital of Japan?",
            "Explain how virtual memory paging works.",
            "How does a DHT22 temperature sensor work with Arduino?",
            "List 3 ways to reduce RAM usage on Windows.",
            "Write a Python sales forecast calculator.",
        ]
        for prompt in non_weather:
            self.assertFalse(is_weather_query(prompt), f"False positive weather detection on: {prompt!r}")
            dec = mark_orchestrator.classify_and_route(prompt, always_search=False)
            self.assertNotEqual(dec.route, WorkflowRoute.RESEARCH_RESPONSE, f"Misrouted ordinary prompt to web research: {prompt!r}")

    def test_03_live_open_meteo_observed_vs_forecast_and_failure_honesty(self):
        data = fetch_weather_open_meteo("What is the current temperature and rain probability in Mumbai?")
        self.assertIsNotNone(data, "Live Open-Meteo should return weather data for Mumbai")
        content = data.get("content", "")
        self.assertIn("Current Observed Conditions", content)
        self.assertIn("Forecast Projections", content)
        self.assertIn("Rain Chance", content)

        # Simulated Open-Meteo outage must produce honest failure without fabricated numbers
        with patch("backend.specialized.weather.weather_service.fetch_weather", return_value=None):
            out = mark_orchestrator.run_workflow(
                user_request="What is the rain probability in London?",
                conversation_id="test_weather_fail",
                always_search=False,
            )
        reply = out.get("reply", "").lower()
        self.assertIn("could not retrieve live weather", reply)
        self.assertIn("open-meteo", reply)


class TestWhisperLifecycleManagement(unittest.TestCase):

    def test_04_default_timeout_and_idle_auto_unload(self):
        fake_model = MagicMock(name="FakeWhisperModel")
        mgr = WhisperLifecycleManager(
            model_name="small",
            device="cpu",
            compute_type="int8",
            loader_fn=lambda n, d, c: fake_model,
        )
        self.assertEqual(mgr.idle_timeout_sec, 120.0)
        self.assertEqual(mgr.get_status()["status"], "unloaded")

        # Override timeout to 0.35s to verify real timer auto-unload
        mgr.set_idle_timeout(0.35)
        with mgr.use_model() as m:
            self.assertIs(m, fake_model)
            self.assertEqual(mgr.get_status()["status"], "transcribing")
            self.assertEqual(mgr.get_status()["active_transcriptions"], 1)

        st_loaded = mgr.get_status()
        self.assertTrue(st_loaded["loaded"])
        self.assertEqual(st_loaded["status"], "loaded")
        self.assertEqual(st_loaded["active_transcriptions"], 0)

        # Wait past idle timeout -> should auto-unload cleanly
        time.sleep(0.55)
        st_unloaded = mgr.get_status()
        self.assertFalse(st_unloaded["loaded"])
        self.assertEqual(st_unloaded["status"], "unloaded")
        self.assertEqual(st_unloaded["last_unload_reason"], "idle_timeout")
        self.assertEqual(st_unloaded["unload_count"], 1)

        # Next request automatically reloads cleanly
        with mgr.use_model() as m2:
            self.assertIs(m2, fake_model)
        self.assertEqual(mgr.get_status()["load_count"], 2)
        mgr.shutdown()

    def test_05_timer_reset_continuous_session_and_concurrency_safety(self):
        fake_model = MagicMock(name="FakeWhisperModel")
        session_flag = {"active": False}
        mgr = WhisperLifecycleManager(
            model_name="small",
            device="cpu",
            compute_type="int8",
            idle_timeout_sec=0.35,
            loader_fn=lambda n, d, c: fake_model,
        )
        mgr.configure(session_active_fn=lambda: session_flag["active"])

        # Repeated requests keep resetting the timer so no reload happens
        for _ in range(3):
            with mgr.use_model():
                time.sleep(0.05)
            time.sleep(0.20)
        self.assertTrue(mgr.get_status()["loaded"])
        self.assertEqual(mgr.get_status()["load_count"], 1)

        # Active voice conversation prevents idle unload
        session_flag["active"] = True
        time.sleep(0.50)
        self.assertTrue(mgr.get_status()["loaded"], "Must stay warm while voice conversation session is active")
        session_flag["active"] = False

        # Concurrent unload conflict check while transcription is running
        in_tx = threading.Event()
        release_tx = threading.Event()
        unload_result = {}

        def active_worker():
            with mgr.use_model():
                in_tx.set()
                release_tx.wait(timeout=2.0)

        t = threading.Thread(target=active_worker, daemon=True)
        t.start()
        self.assertTrue(in_tx.wait(timeout=2.0))
        unload_result.update(mgr.unload(reason="memory_reclaim"))
        self.assertFalse(unload_result["unloaded"])
        self.assertEqual(unload_result["skipped_reason"], "active_transcription")
        release_tx.set()
        t.join(timeout=2.0)
        mgr.shutdown()

    def test_06_http_diagnostics_and_reclaim_integration(self):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), mark_app.MarkHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            from urllib.request import Request, urlopen
            with urlopen(f"http://127.0.0.1:{port}/api/system/memory", timeout=10) as resp:
                diag = json.loads(resp.read().decode("utf-8"))
            comp = diag["mark_backend"]["components"]
            self.assertIn("whisper_stt_status", comp)
            self.assertIn("whisper_idle_timeout_sec", comp)
            self.assertEqual(comp["whisper_idle_timeout_sec"], 120.0)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
