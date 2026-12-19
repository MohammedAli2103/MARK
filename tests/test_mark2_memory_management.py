"""
Mark 2.0 Memory Management, Resource Guard, Optimization & Diagnostics Test Suite.
Covers all 7 required test scenarios:
  1. Normal memory conditions
  2. Warning-level memory pressure & reduced context
  3. Critical memory pressure & non-contradictory guard logic (including historical 703 MB / 95.6% repro)
  4. Model loading, live VRAM probing, & bounded keep_alive
  5. Repeated chatbot requests without unbounded history growth
  6. Recovery after unloading a model
  7. Lightweight requests & HTTP diagnostics under critical memory pressure
"""

from collections import namedtuple
import http.server
import json
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as mark_app
from backend.stability.runtime_manager import (
    MemoryPressureLevel,
    ResourceMonitor,
    build_user_facing_error,
)
from backend.mroce.budgeter import OutputBudgeter, TaskCategory
from backend.model_router.router import ModelRouter
from backend.performance.monitor import PerformanceMonitor


FakeVM = namedtuple("FakeVM", ["total", "available", "percent"])
MIB = 1024 * 1024


def _make_vm(total_mb: float, avail_mb: float) -> FakeVM:
    pct = round(((total_mb - avail_mb) / total_mb) * 100.0, 1)
    return FakeVM(total=int(total_mb * MIB), available=int(avail_mb * MIB), percent=pct)


class TestMemoryGuardAndOptimization(unittest.TestCase):

    def test_01_normal_memory_conditions(self):
        rm = ResourceMonitor(warn_free_ram_mb=1024.0, warn_ram_percent=90.0, min_free_ram_mb=350.0, max_ram_percent=98.0)
        fake_vm = _make_vm(16013.0, 4200.0)  # 73.8% used, 4200 MB free
        with patch("backend.stability.runtime_manager.psutil.virtual_memory", return_value=fake_vm):
            res = rm.assess_memory()
            ok, reason = rm.check_capacity()
        self.assertEqual(res["level"], MemoryPressureLevel.NORMAL.value)
        self.assertFalse(res["lightweight_mode"])
        self.assertTrue(res["can_run_heavy"])
        self.assertTrue(ok)
        self.assertIn("4200 MB", reason)

    def test_02_warning_pressure_enables_lightweight_and_reduces_context(self):
        rm = ResourceMonitor(warn_free_ram_mb=1024.0, warn_ram_percent=90.0, min_free_ram_mb=350.0, max_ram_percent=98.0)
        # Reproduces historical 703 MB free / 95.6% used condition on 16 GB laptop
        fake_vm = _make_vm(16013.0, 703.0)
        with patch("backend.stability.runtime_manager.psutil.virtual_memory", return_value=fake_vm):
            res = rm.assess_memory()
            ok, reason = rm.check_capacity()
        # Must be WARNING (NOT CRITICAL false block) and allow graceful execution
        self.assertEqual(res["level"], MemoryPressureLevel.WARNING.value)
        self.assertTrue(res["lightweight_mode"])
        self.assertTrue(res["can_run_heavy"])
        self.assertTrue(ok)
        self.assertIn("warning", reason.lower())
        self.assertNotIn("< 450 MB", reason)

        # OutputBudgeter scales down num_ctx cleanly in lightweight mode
        budgeter = OutputBudgeter()
        b_light = budgeter.calculate_budget(TaskCategory.CODE_GENERATION, performance_mode="QUALITY", lightweight_mode=True)
        self.assertLessEqual(b_light.num_ctx, 4096)
        self.assertLessEqual(b_light.num_predict, int(b_light.num_ctx * 0.45))

    def test_03_critical_memory_pressure_consistent_reporting(self):
        rm = ResourceMonitor(warn_free_ram_mb=1024.0, warn_ram_percent=90.0, min_free_ram_mb=350.0, max_ram_percent=98.0)
        fake_vm = _make_vm(16013.0, 260.0)  # 260 MB free (< 350 MB critical) and 98.4% used
        with patch("backend.stability.runtime_manager.psutil.virtual_memory", return_value=fake_vm):
            res = rm.assess_memory()
            ok, reason = rm.check_capacity()
        self.assertEqual(res["level"], MemoryPressureLevel.CRITICAL.value)
        self.assertFalse(res["can_run_heavy"])
        self.assertTrue(res["can_run_lightweight"])
        self.assertFalse(ok)
        self.assertIn("350 MB", reason)
        self.assertIn("260 MB", reason)
        err = build_user_facing_error("RESOURCE_EXHAUSTION", reason)
        self.assertIn("260 MB", err)

    def test_04_model_router_vram_probe_and_bounded_keep_alive(self):
        pm = PerformanceMonitor()
        snap = pm.sample_system(refresh_vram=True)
        # Ensure real or cleanly probed attributes (never raises AttributeError on vram_free_mb)
        self.assertTrue(hasattr(snap, "vram_free_mb"))

        router = ModelRouter()
        with patch("backend.stability.runtime_manager.resource_monitor.is_lightweight_mode", return_value=True):
            dec = router.route("Explain quicksort algorithm in detail")
        self.assertLessEqual(dec.options["num_ctx"], 4096)
        self.assertEqual(dec.keep_alive, "90s")
        self.assertFalse(dec.think)

        # Normal routing never uses infinite keep_alive=-1
        with patch("backend.stability.runtime_manager.resource_monitor.is_lightweight_mode", return_value=False):
            dec_norm = router.route("Hello Mark")
        self.assertNotEqual(str(dec_norm.keep_alive), "-1")

    def test_05_repeated_chatbot_turns_stay_memory_bounded(self):
        with mark_app._conversation_lock:
            original = list(mark_app._conversation_history)
            mark_app._conversation_history.clear()
        try:
            for i in range(45):
                mark_app.commit_conversation_turn(f"Test user message {i}", f"Test assistant reply {i}")
            with mark_app._conversation_lock:
                self.assertLessEqual(len(mark_app._conversation_history), 60)
        finally:
            with mark_app._conversation_lock:
                mark_app._conversation_history[:] = original

    def test_06_recovery_after_unloading_model(self):
        rm = ResourceMonitor(warn_free_ram_mb=1024.0, warn_ram_percent=90.0, min_free_ram_mb=350.0, max_ram_percent=98.0)
        # First reading CRITICAL -> unload frees memory -> second reading NORMAL
        vms = [_make_vm(16013.0, 250.0), _make_vm(16013.0, 3200.0)]
        call_idx = {"i": 0}

        def next_vm():
            idx = min(call_idx["i"], len(vms) - 1)
            call_idx["i"] += 1
            return vms[idx]

        with patch("backend.stability.runtime_manager.psutil.virtual_memory", side_effect=next_vm), \
             patch("backend.model_router.lifecycle.model_lifecycle_manager.get_loaded_models", return_value=[{"name": "qwen3.5:4b"}]), \
             patch("backend.model_router.lifecycle.model_lifecycle_manager.active_lease_count", return_value=0), \
             patch("backend.model_router.lifecycle.model_lifecycle_manager.unload_model", return_value=(True, 0.2, "Unloaded")) as mock_unload:
            rec = rm.reclaim_memory(aggressive=True, unload_ollama=True)

        self.assertTrue(mock_unload.called)
        self.assertTrue(rec["recovered_to_normal"])
        self.assertGreater(rec["freed_ram_mb"], 2500.0)
        self.assertEqual(rec["after"]["level"], MemoryPressureLevel.NORMAL.value)

        # And check_capacity(auto_reclaim=True) recovers automatically
        vms2 = [_make_vm(16013.0, 280.0), _make_vm(16013.0, 280.0), _make_vm(16013.0, 2400.0)]
        idx2 = {"i": 0}

        def next_vm2():
            i = min(idx2["i"], len(vms2) - 1)
            idx2["i"] += 1
            return vms2[i]

        with patch("backend.stability.runtime_manager.psutil.virtual_memory", side_effect=next_vm2), \
             patch("backend.model_router.lifecycle.model_lifecycle_manager.get_loaded_models", return_value=[{"name": "qwen3.5:4b"}]), \
             patch("backend.model_router.lifecycle.model_lifecycle_manager.active_lease_count", return_value=0), \
             patch("backend.model_router.lifecycle.model_lifecycle_manager.unload_model", return_value=(True, 0.1, "Unloaded")):
            ok, msg = rm.check_capacity(auto_reclaim=True)
        self.assertTrue(ok)
        self.assertIn("Recovered", msg)

    def test_07_lightweight_commands_and_http_diagnostics_under_pressure(self):
        from backend.operator_core.engine import operator_engine

        # Lightweight operator commands bypass Ollama and succeed even under critical RAM
        critical_vm = _make_vm(16013.0, 220.0)
        with patch("backend.stability.runtime_manager.psutil.virtual_memory", return_value=critical_vm):
            dec = operator_engine.classify_and_plan("check memory status")
            self.assertTrue(dec.is_operator_intent)
            self.assertEqual(dec.intent, "system_memory_status")
            self.assertIn("CRITICAL", dec.direct_reply)
            self.assertIn("220 MB available", dec.direct_reply)

        # Verify HTTP endpoints /api/system/memory and /api/system/memory/free directly
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), mark_app.MarkHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            from urllib.request import Request, urlopen
            with urlopen(f"http://127.0.0.1:{port}/api/system/memory", timeout=10) as resp:
                self.assertEqual(resp.status, 200)
                diag = json.loads(resp.read().decode("utf-8"))

            for key in ("ram", "gpu", "ollama", "mark_backend", "thresholds", "pressure_level", "lightweight_mode"):
                self.assertIn(key, diag)
            for r_key in ("total_mb", "available_mb", "used_mb", "percent"):
                self.assertIn(r_key, diag["ram"])
            for th_key in ("warning_free_ram_mb", "warning_ram_percent", "critical_free_ram_mb", "critical_ram_percent"):
                self.assertIn(th_key, diag["thresholds"])
            self.assertIn("process_ram_mb", diag["ollama"])
            self.assertIn("active_model", diag["ollama"])
            self.assertIn("model_loading_status", diag["ollama"])
            self.assertIn("process_ram_mb", diag["mark_backend"])

            req_free = Request(
                f"http://127.0.0.1:{port}/api/system/memory/free",
                data=json.dumps({"aggressive": False, "unload_ollama": False}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_free, timeout=10) as resp2:
                self.assertEqual(resp2.status, 200)
                free_res = json.loads(resp2.read().decode("utf-8"))
                self.assertIn("freed_ram_mb", free_res)
                self.assertIn("diagnostics", free_res)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
