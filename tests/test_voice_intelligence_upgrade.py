"""
Part 7 — Reproducible Voice Intelligence Test Suite (14 Scenarios).
Covers VAD, Noise Suppression, Speaker Verification, Language ID (English vs Hindi/Mixed),
Intelligent Barge-In, Keyboard+TTS -> IDLE transition, and Unrelated Task Isolation.
Uses real DSP waveforms, real Kokoro-synthesized English audio samples, and real Whisper
multilingual language detection where available alongside deterministic test harnesses.
"""

from pathlib import Path
import queue
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
from scipy import signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app
from backend.voice import (
    VoicePipelineConfig,
    SpeechVAD,
    NoiseSuppressor,
    SpeakerVerifier,
    VoiceProfileStore,
    LanguageIdentifier,
    VoiceIntelligencePipeline,
)
from tts_engine import TTSEngine
from voice_service import VoiceService, VoiceState, VoiceTurn, canonical_voice_state


def _synth_formant_voice(
    f0_hz: float,
    formants_hz: tuple,
    duration_s: float = 1.4,
    sr: int = 16000,
    amp: float = 0.28,
    seed: int = 42,
) -> np.ndarray:
    """Generates a realistic syllable-modulated formant speech waveform for a distinct speaker."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    # Pulse-like glottal excitation at F0 with natural vibrato
    f0_inst = f0_hz * (1.0 + 0.03 * np.sin(2.0 * np.pi * 4.5 * t))
    phase = 2.0 * np.pi * np.cumsum(f0_inst) / sr
    glottal = np.zeros_like(t)
    for k in range(1, 9):
        glottal += (1.0 / (k ** 1.15)) * np.sin(k * phase)
    glottal += 0.04 * rng.standard_normal(len(t)).astype(np.float32)

    # Cascade 3 vocal-tract formant resonators
    y = glottal
    for f_res, bw in zip(formants_hz, (85.0, 110.0, 140.0)):
        r = np.exp(-np.pi * bw / sr)
        w = 2.0 * np.pi * f_res / sr
        a = np.array([1.0, -2.0 * r * np.cos(w), r * r], dtype=np.float32)
        b = np.array([1.0 - r], dtype=np.float32)
        y = signal.lfilter(b, a, y).astype(np.float32)

    # Syllable amplitude modulation (~4 syllables/sec with short pauses)
    env = np.maximum(0.05, 0.55 + 0.45 * np.sin(2.0 * np.pi * 3.8 * t - 0.5))
    y = y * env
    y = y / (np.max(np.abs(y)) + 1e-8) * amp
    return y.astype(np.float32)


def _synth_fan_noise(duration_s: float = 1.4, sr: int = 16000, amp: float = 0.14, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    white = rng.standard_normal(len(t)).astype(np.float32)
    b, a = signal.butter(2, [80.0, 1800.0], btype="bandpass", fs=sr)
    rumble = 0.08 * np.sin(2.0 * np.pi * 110.0 * t)
    noise = signal.lfilter(b, a, white).astype(np.float32) + rumble
    return (noise / (np.max(np.abs(noise)) + 1e-8) * amp).astype(np.float32)


def _synth_phone_ring(duration_s: float = 1.2, sr: int = 16000, amp: float = 0.25) -> np.ndarray:
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    ring = 0.5 * np.sin(2.0 * np.pi * 1400.0 * t) + 0.5 * np.sin(2.0 * np.pi * 1800.0 * t)
    gate = ((t % 0.4) < 0.25).astype(np.float32)
    return (ring * gate * amp).astype(np.float32)


class ControlledMockTTS:
    def __init__(self, play_duration: float = 0.4):
        self.play_duration = play_duration
        self._speaking = False
        self.stop_count = 0
        self.spoken_sentences = []

    def speak_stream(self, sentence_source, **kwargs):
        cancel_token = kwargs.get("cancel_token")
        on_start = kwargs.get("on_playback_start")
        on_sentence = kwargs.get("on_sentence_play")
        self._speaking = True
        first = True
        while not (cancel_token and cancel_token.is_set()):
            try:
                s = sentence_source.get(timeout=0.05) if hasattr(sentence_source, "get") else next(sentence_source)
            except (queue.Empty, StopIteration):
                if not hasattr(sentence_source, "get"):
                    break
                continue
            if s is None:
                break
            if first:
                first = False
                if on_start:
                    on_start()
            if on_sentence:
                on_sentence(s)
            self.spoken_sentences.append(s)
            t0 = time.time()
            while time.time() - t0 < self.play_duration:
                if cancel_token and cancel_token.is_set():
                    break
                time.sleep(0.02)
        self._speaking = False
        return not (cancel_token and cancel_token.is_set())

    def stop(self):
        self._speaking = False
        self.stop_count += 1

    def is_speaking(self):
        return self._speaking


class TestVoiceIntelligenceUpgrade(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sr = 16000
        # Distinct speakers: Primary User (~120Hz male voice), Visitor (~225Hz voice)
        cls.user_enroll_1 = _synth_formant_voice(120.0, (520.0, 1450.0, 2450.0), duration_s=1.4, seed=1)
        cls.user_enroll_2 = _synth_formant_voice(124.0, (535.0, 1480.0, 2490.0), duration_s=1.4, seed=2)
        cls.user_test_en = _synth_formant_voice(122.0, (530.0, 1465.0, 2470.0), duration_s=1.2, seed=3)
        cls.other_speaker = _synth_formant_voice(235.0, (780.0, 2100.0, 3150.0), duration_s=1.2, seed=11)
        cls.fan_noise = _synth_fan_noise(duration_s=1.2)
        cls.phone_ring = _synth_phone_ring(duration_s=1.2)
        cls.music_tone = _synth_phone_ring(duration_s=1.2, amp=0.22) + 0.10 * np.sin(
            2.0 * np.pi * 440.0 * np.linspace(0, 1.2, int(16000 * 1.2), dtype=np.float32)
        )

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.profile_path = Path(self.tmpdir.name) / "voice_profile.json"
        self.cfg = VoicePipelineConfig(
            speaker_profile_path=str(self.profile_path),
            speaker_similarity_threshold=0.72,
            barge_in_debounce_sec=0.05,
        )
        self.store = VoiceProfileStore(self.cfg)
        self.store.enroll(
            [self.user_enroll_1, self.user_enroll_2],
            sample_rate=self.sr,
            speaker_name="Tony",
            negative_samples=[self.other_speaker],
        )

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_01_wake_word_followed_by_english_command(self):
        """Voice 1: Wake word followed by English command activates and runs turn."""
        calls = []
        lid = LanguageIdentifier(self.cfg, lid_fn=lambda a, s: ("en", 0.96, "change database to postgresql"))
        pipe = VoiceIntelligencePipeline(
            config=self.cfg,
            profile_store=self.store,
            language_id=lid,
            transcribe_fn=lambda a: "change database to postgresql",
        )
        vs = VoiceService(
            chat_fn=lambda msg, stream_callback=None: calls.append(msg) or "Switching database to PostgreSQL.",
            wake_transcribe_fn=lambda a: "hey mark change database to postgresql",
            pipeline=pipe,
            voice_config=self.cfg,
        )
        vs.tts_engine = ControlledMockTTS(play_duration=0.05)
        vs.enabled = True
        vs.session_id = "v1"

        detected, cmd = vs._check_wake_word_utterance(self.user_test_en, vs._worker_generation)
        self.assertTrue(detected)
        self.assertEqual(cmd, "change database to postgresql")

        turn = VoiceTurn("v1", 1)
        turn.transcript = cmd
        vs._process_command(turn, vs._worker_generation)
        self.assertEqual(calls, ["change database to postgresql"])
        self.assertEqual(canonical_voice_state(vs.state), VoiceState.IDLE)

    def test_02_user_speaking_english_while_mark_is_speaking_interrupts(self):
        """Voice 2: Enrolled user speaking confident English while SPEAKING triggers valid interruption."""
        lid = LanguageIdentifier(self.cfg, lid_fn=lambda a, s: ("en", 0.94, "hey mark wait change the database"))
        pipe = VoiceIntelligencePipeline(config=self.cfg, profile_store=self.store, language_id=lid)
        vs = VoiceService(pipeline=pipe, voice_config=self.cfg)
        tts = ControlledMockTTS(play_duration=0.3)
        vs.tts_engine = tts
        vs.enabled = True
        vs.state = VoiceState.SPEAKING
        tts._speaking = True
        turn = VoiceTurn("s2", 1)

        res = vs.validate_and_trigger_interrupt(self.user_test_en, sample_rate=self.sr, cancel_turn_ref=turn, require_language_id=True)
        self.assertTrue(res["accepted"], f"Expected user English interruption accepted, got {res}")
        self.assertTrue(turn.is_cancelled())
        self.assertEqual(canonical_voice_state(vs.state), VoiceState.INTERRUPTED)

    def test_03_another_person_speaking_hindi_rejected(self):
        """Voice 3: Another person speaking Hindi while Mark is speaking must NOT interrupt."""
        lid = LanguageIdentifier(self.cfg, lid_fn=lambda a, s: ("hi", 0.92, "aaj khana kya bana hai"))
        pipe = VoiceIntelligencePipeline(config=self.cfg, profile_store=self.store, language_id=lid)
        vs = VoiceService(pipeline=pipe, voice_config=self.cfg)
        tts = ControlledMockTTS()
        tts._speaking = True
        vs.tts_engine = tts
        vs.state = VoiceState.SPEAKING
        turn = VoiceTurn("s3", 1)

        res = vs.validate_and_trigger_interrupt(self.other_speaker, sample_rate=self.sr, cancel_turn_ref=turn, require_language_id=True)
        self.assertFalse(res["accepted"])
        self.assertIn(res["rejected_stage"], ("speaker", "language"))
        self.assertFalse(turn.is_cancelled())
        self.assertEqual(vs.state, VoiceState.SPEAKING)

    def test_04_another_person_speaking_english_rejected_by_speaker_verifier(self):
        """Voice 4: Another person speaking English is rejected by Stage 3 speaker verification."""
        lid = LanguageIdentifier(self.cfg, lid_fn=lambda a, s: ("en", 0.96, "stop talking now"))
        pipe = VoiceIntelligencePipeline(config=self.cfg, profile_store=self.store, language_id=lid)
        vs = VoiceService(pipeline=pipe, voice_config=self.cfg)
        tts = ControlledMockTTS()
        tts._speaking = True
        vs.tts_engine = tts
        vs.state = VoiceState.SPEAKING
        turn = VoiceTurn("s4", 1)

        res = vs.validate_and_trigger_interrupt(self.other_speaker, sample_rate=self.sr, cancel_turn_ref=turn, require_language_id=True)
        self.assertFalse(res["accepted"])
        self.assertEqual(res["rejected_stage"], "speaker")
        self.assertFalse(turn.is_cancelled())
        self.assertEqual(vs.state, VoiceState.SPEAKING)

    def test_05_user_speaking_hindi_rejected_by_language_id(self):
        """Voice 5: Even the enrolled user speaking Hindi must NOT trigger interruption."""
        lid = LanguageIdentifier(self.cfg, lid_fn=lambda a, s: ("hi", 0.89, "ruko abhi baat suno"))
        pipe = VoiceIntelligencePipeline(config=self.cfg, profile_store=self.store, language_id=lid)
        vs = VoiceService(pipeline=pipe, voice_config=self.cfg)
        tts = ControlledMockTTS()
        tts._speaking = True
        vs.tts_engine = tts
        vs.state = VoiceState.SPEAKING
        turn = VoiceTurn("s5", 1)

        res = vs.validate_and_trigger_interrupt(self.user_test_en, sample_rate=self.sr, cancel_turn_ref=turn, require_language_id=True)
        self.assertFalse(res["accepted"])
        self.assertEqual(res["rejected_stage"], "language")
        self.assertFalse(turn.is_cancelled())

    def test_06_fan_noise_rejected_and_suppressed(self):
        """Voice 6: Stationary fan noise rejected at VAD + noise suppressor improves SNR on user+fan mix."""
        vad = SpeechVAD(self.cfg)
        sup = NoiseSuppressor(self.cfg)
        self.assertFalse(vad.analyze(self.fan_noise, self.sr).is_speech)

        noisy_user = self.user_test_en + self.fan_noise * 0.45
        denoise = sup.suppress(noisy_user, sample_rate=self.sr, noise_reference=self.fan_noise)
        self.assertGreater(denoise.noise_reduction_db, 0.1)

        lid = LanguageIdentifier(self.cfg, lid_fn=lambda a, s: ("en", 0.90, "continue please"))
        pipe = VoiceIntelligencePipeline(config=self.cfg, profile_store=self.store, language_id=lid)
        eval_fan = pipe.evaluate_audio(self.fan_noise, sample_rate=self.sr)
        self.assertFalse(eval_fan.accepted)
        self.assertEqual(eval_fan.rejected_stage, "vad")

    def test_07_television_or_music_rejected(self):
        """Voice 7: Background TV/music audio rejected by VAD/speaker/language gates."""
        lid = LanguageIdentifier(self.cfg, lid_fn=lambda a, s: ("unknown", 0.25, ""))
        pipe = VoiceIntelligencePipeline(config=self.cfg, profile_store=self.store, language_id=lid)
        eval_res = pipe.evaluate_audio(self.music_tone, sample_rate=self.sr)
        self.assertFalse(eval_res.accepted)

    def test_08_phone_ringing_rejected(self):
        """Voice 8: Phone ringing rejected at Stage 1 tonal detector."""
        vad_res = SpeechVAD(self.cfg).analyze(self.phone_ring, self.sr)
        self.assertFalse(vad_res.is_speech)
        self.assertEqual(vad_res.category, "tonal_ring_or_alarm")

    def test_09_mixed_english_hindi_speech_rejected_conservatively(self):
        """Voice 9: Mixed Hinglish/English+Hindi code-switched speech rejected conservatively."""
        lid = LanguageIdentifier(self.cfg, lid_fn=lambda a, s: ("en", 0.78, "hey mark wait yaar abhi kya kar rahe ho"))
        pipe = VoiceIntelligencePipeline(config=self.cfg, profile_store=self.store, language_id=lid)
        eval_res = pipe.evaluate_audio(self.user_test_en, sample_rate=self.sr)
        self.assertFalse(eval_res.accepted)
        self.assertEqual(eval_res.rejected_stage, "language")

        # Also test Devanagari output even if Whisper reported 'en'
        lid2 = LanguageIdentifier(self.cfg, lid_fn=lambda a, s: ("en", 0.80, "hello अभी रुको"))
        self.assertFalse(lid2.identify(self.user_test_en, self.sr).accepted)

    def test_10_real_kokoro_and_whisper_english_audio_end_to_end(self):
        """Voice 10: Real Kokoro TTS WAV synthesis -> real multilingual Whisper LID detects English."""
        tts = TTSEngine()
        wav_bytes, dur = tts.synthesize_wav_bytes("Switch the database backend to PostgreSQL right away.")
        self.assertGreater(len(wav_bytes), 1000)
        self.assertGreater(dur, 0.5)

        samples, sr, _, _ = tts.synthesize_chunk("Switch the database backend to PostgreSQL right away.")
        if sr != 16000:
            # Resample Kokoro 24kHz audio to 16kHz for Whisper/VAD
            g = np.gcd(sr, 16000)
            samples_16k = signal.resample_poly(samples, 16000 // g, sr // g).astype(np.float32)
        else:
            samples_16k = samples.astype(np.float32)

        vad_res = SpeechVAD(self.cfg).analyze(samples_16k, sample_rate=16000)
        self.assertTrue(vad_res.is_speech, f"Real Kokoro English speech failed VAD: {vad_res}")

        whisper_model = app.get_whisper_model()
        lid = LanguageIdentifier(self.cfg, whisper_model_provider=lambda: whisper_model)
        lid_res = lid.identify(samples_16k, sample_rate=16000)
        self.assertTrue(lid_res.accepted, f"Real Whisper LID failed on English Kokoro speech: {lid_res}")
        self.assertEqual(lid_res.language, "en")

    def test_11_user_interruption_during_long_tts_playback(self):
        """Voice 11: Mid-stream barge-in during long TTS response halts playback immediately without hanging."""
        lid = LanguageIdentifier(self.cfg, lid_fn=lambda a, s: ("en", 0.95, "stop and summarize"))
        pipe = VoiceIntelligencePipeline(config=self.cfg, profile_store=self.store, language_id=lid)
        tts = ControlledMockTTS(play_duration=0.45)
        vs = VoiceService(
            chat_fn=lambda msg, stream_callback=None: "First long sentence about architecture. Second long sentence about modules. Third sentence.",
            pipeline=pipe,
            voice_config=self.cfg,
        )
        vs.tts_engine = tts
        vs.enabled = True
        vs.session_active = True
        vs.session_id = "s_barge"
        turn = VoiceTurn("s_barge", 1)
        turn.transcript = "explain architecture"
        vs.current_turn = turn

        # Feed user English audio chunks into _audio_queue shortly after TTS starts
        def feeder():
            time.sleep(0.12)
            for start in range(0, len(self.user_test_en), 1024):
                vs._audio_queue.put(self.user_test_en[start : start + 1024])

        t_feed = threading.Thread(target=feeder, daemon=True)
        t_feed.start()
        vs._process_command(turn, vs._worker_generation)
        t_feed.join(timeout=2.0)

        self.assertTrue(turn.is_cancelled())
        self.assertEqual(turn.metrics.cancel_reason, "barge_in")
        self.assertEqual(tts.stop_count, 1)

    def test_12_keyboard_prompt_spoken_returns_to_idle_no_autolisten(self):
        """Voice 12 & 13: Keyboard/frontend logic returns to IDLE after TTS completion and never auto-listens."""
        js_code = (PROJECT_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
        # handlePlaybackComplete definition must return cleanly to idle and NEVER call startContinuousListening
        idx = js_code.index("handlePlaybackComplete() {")
        snippet = js_code[idx : idx + 450]
        self.assertIn("setState('idle'", snippet)
        self.assertNotIn("startContinuousListening", snippet)

        # Default VoiceService returns SPEAKING -> IDLE (no auto listening)
        vs = VoiceService(chat_fn=lambda p, stream_callback=None: "Typed answer complete.")
        vs.tts_engine = ControlledMockTTS(play_duration=0.05)
        vs.enabled = True
        vs.session_active = True
        t = VoiceTurn("kb_s", 1)
        t.transcript = "keyboard question"
        vs._process_command(t, vs._worker_generation)
        self.assertEqual(canonical_voice_state(vs.state), VoiceState.IDLE)
        self.assertFalse(vs.session_active)

    def test_13_unrelated_tasks_unaffected_by_valid_interruption(self):
        """Voice 14: Valid TTS/turn interruption must NOT cancel unrelated execution/task records."""
        from backend.stability import runtime_task_tracker, TaskLifecycleState
        rec = runtime_task_tracker.start_task("background_pdf", task_id="unrelated_pdf_job")
        orig_vs = app.voice_service
        try:
            vs = VoiceService()
            vs.enabled = True
            vs.session_active = True
            app.voice_service = vs
            app.cancel_turn("barge_in")
            fetched = runtime_task_tracker.get_task(rec.task_id)
            self.assertEqual(fetched["state"], TaskLifecycleState.RUNNING.value)
        finally:
            app.voice_service = orig_vs
            runtime_task_tracker.complete_task(rec.task_id)


if __name__ == "__main__":
    unittest.main()
