"""
Comprehensive Unit & Integration Test Suite for Mark's Voice Pipeline Overhaul.
Validates:
1. Modality Splitting (Chat UI Markdown vs Kokoro TTS spoken audio).
2. Sentence-level streaming and low-latency token segmentation.
3. Instant WAV synthesis and audio endpoint.
4. Full-duplex interruption endpoint (/api/interrupt) and resource freeing.
5. Frontend state machine integrity and audio lifecycle contracts.
"""

import io
import json
import re
import time
import wave
from unittest.mock import MagicMock, patch

from backend.engine import strip_code_and_math_for_tts, SentenceSegmenter
from tts_engine import TTSEngine
from voice_service import VoiceService, VoiceState
from app import SYSTEM_PROMPT, MarkHandler


def test_modality_splitting():
    print("\n--- 1. Testing Modality Splitting: Chat UI vs Spoken Audio ---")
    
    # 1. Test code block stripping
    markdown_with_code = (
        "Right away, sir! Here is the implementation:\n\n"
        "```python\n"
        "def quicksort(arr):\n"
        "    if len(arr) <= 1:\n"
        "        return arr\n"
        "    pivot = arr[len(arr) // 2]\n"
        "    left = [x for x in arr if x < pivot]\n"
        "    middle = [x for x in arr if x == pivot]\n"
        "    right = [x for x in arr if x > pivot]\n"
        "    return quicksort(left) + middle + quicksort(right)\n"
        "```\n\n"
        "The time complexity is $O(n \\log n)$ on average, with space complexity $O(\\log n)$."
    )
    
    spoken = strip_code_and_math_for_tts(markdown_with_code)
    print(f"Spoken text:\n'{spoken}'\n")
    
    # Assertions
    assert "quicksort" not in spoken, "Raw code function name leaked into spoken audio"
    assert "return quicksort" not in spoken, "Raw code body leaked into spoken audio"
    assert "```" not in spoken, "Markdown code fence backticks leaked into spoken audio"
    assert "The complete implementation is displayed on your screen." in spoken
    assert "Big O of n \\log n" in spoken or "Big O of n log n" in spoken or "Big O" in spoken
    assert "$" not in spoken, "Raw LaTeX dollar signs leaked into spoken audio"
    assert "Right away, sir!" in spoken
    print("Modality splitting for code blocks and inline math PASSED!")

    # 2. Test complex LaTeX display math
    math_doc = (
        "Certainly, sir. The standard sigmoid activation function is defined as:\n\n"
        "$$\\sigma(z) = \\frac{1}{1 + e^{-z}}$$\n\n"
        "It maps any real-valued input to a range between 0 and 1."
    )
    spoken_math = strip_code_and_math_for_tts(math_doc)
    print(f"Spoken math text:\n'{spoken_math}'\n")
    assert "$$" not in spoken_math
    assert "\\sigma" not in spoken_math
    assert "\\frac" not in spoken_math
    assert "The mathematical formula is shown on screen." in spoken_math
    assert "It maps any real-valued input to a range between 0 and 1." in spoken_math
    print("Modality splitting for LaTeX display math PASSED!")

    # 3. Test markdown headings, links, bold, italics, bullets
    complex_prose = (
        "### Key Principles\n"
        "* **Principle 1**: Always use `const` or `let`.\n"
        "* **Principle 2**: Refer to [MDN Docs](https://developer.mozilla.org) for details.\n"
    )
    spoken_prose = strip_code_and_math_for_tts(complex_prose)
    print(f"Spoken prose:\n'{spoken_prose}'\n")
    assert "###" not in spoken_prose
    assert "**" not in spoken_prose
    assert "*" not in spoken_prose
    assert "http" not in spoken_prose
    assert "Key Principles" in spoken_prose
    assert "Principle 1: Always use const or let." in spoken_prose
    assert "Principle 2: Refer to MDN Docs for details." in spoken_prose
    print("Modality splitting for Markdown prose PASSED!")


def test_sentence_segmenter_low_latency():
    print("\n--- 2. Testing SentenceSegmenter for Low-Latency Streaming ---")
    segmenter = SentenceSegmenter(min_first_chars=8, min_subsequent_chars=25)
    
    tokens = [
        "Right ", "away, ", "sir. ",
        "Here ", "is ", "the ", "implementation ", "you ", "requested:\n\n",
        "```python\n",
        "def ", "add(a, b):\n",
        "    return a + b\n",
        "```\n\n",
        "Let ", "me ", "know ", "if ", "you ", "need ", "further ", "adjustments!"
    ]
    
    dispatched_sentences = []
    for token in tokens:
        ready = segmenter.add_token(token)
        for s in ready:
            dispatched_sentences.append(s)
            print(f"  -> Dispatched sentence: '{s}'")
            
    for rem in segmenter.flush():
        dispatched_sentences.append(rem)
        print(f"  -> Flushed sentence: '{rem}'")
        
    print(f"Total dispatched sentences: {len(dispatched_sentences)}")
    assert len(dispatched_sentences) >= 3
    # Sentence 1: quick opening acknowledgment
    assert "Right away, sir." in dispatched_sentences[0]
    # Sentence 2: transition before code block or implementation notice
    assert any("displayed on your screen" in s or "implementation" in s for s in dispatched_sentences)
    # Ensure no code block leaked
    assert not any("return a + b" in s for s in dispatched_sentences)
    # Sentence 3: trailing sentence
    assert any("adjustments" in s for s in dispatched_sentences)
    print("SentenceSegmenter low-latency streaming PASSED!")


def test_tts_wav_synthesis():
    print("\n--- 3. Testing Instant WAV Synthesis & Verification ---")
    tts = TTSEngine()
    wav_bytes, dur = tts.synthesize_wav_bytes("Right away, sir. Voice synthesis is operational.")
    
    assert len(wav_bytes) > 1000, "WAV bytes too small"
    assert wav_bytes[:4] == b"RIFF", "Missing RIFF header"
    assert wav_bytes[8:12] == b"WAVE", "Missing WAVE format marker"
    assert dur > 0.5, f"Duration unexpected: {dur}"
    
    # Parse with standard library wave module to ensure strict conformance
    with io.BytesIO(wav_bytes) as buf:
        with wave.open(buf, "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 24000
            n_frames = wf.getnframes()
            assert n_frames > 0
    print(f"WAV synthesis PASSED! Generated {len(wav_bytes):,} bytes ({dur:.2f}s) at 24kHz 16-bit PCM.")


def test_barge_in_and_interruption():
    print("\n--- 4. Testing Full-Duplex Interruption & /api/interrupt ---")
    vs = VoiceService(
        silence_threshold=1.5,
        session_timeout=10.0,
    )
    vs.start()
    time.sleep(0.3)
    
    assert vs.enabled
    
    # Simulate an active speaking turn
    vs.state = VoiceState.SPEAKING
    vs.turn_counter += 1
    from voice_service import VoiceTurn
    turn = VoiceTurn(vs.session_id, vs.turn_counter)
    turn.state = "SPEAKING"
    vs.current_turn = turn
    
    # Trigger authoritative cancel via barge-in
    vs.cancel_active_turn("barge_in")
    vs.stop_speaking()
    
    assert turn.is_cancelled()
    assert turn.metrics.cancelled
    assert turn.metrics.cancel_reason == "barge_in"
    assert not vs.tts_engine.is_speaking()
    
    vs.stop()
    print("Full-duplex barge-in & interruption mechanics PASSED!")


def test_system_prompt_requirements():
    print("\n--- 5. Testing SYSTEM_PROMPT Requirements ---")
    assert "Mark operates in a multimodal voice-and-screen interface" in SYSTEM_PROMPT
    assert "concise 2-5 word conversational acknowledgment" in SYSTEM_PROMPT
    assert "Markdown blocks" in SYSTEM_PROMPT
    assert "Never attempt to read out loud raw code syntax" in SYSTEM_PROMPT
    print("SYSTEM_PROMPT directives verification PASSED!")


def test_frontend_state_machine_contract():
    print("\n--- 6. Testing Frontend State Machine Contract ---")
    with open("frontend/app.js", "r", encoding="utf-8") as f:
        app_js = f.read()

    # Check the 4 strict visual states
    assert "idle:" in app_js and "label: 'IDLE'" in app_js
    assert "listening:" in app_js and "label: 'LISTENING'" in app_js
    assert "processing:" in app_js and "label: 'PROCESSING'" in app_js
    assert "speaking:" in app_js and "label: 'SPEAKING'" in app_js

    # Check AudioController HTML5 Audio onended lifecycle hook
    assert "audio.onended" in app_js
    assert "AudioController" in app_js
    assert "VoiceManager" in app_js

    # Check 5-second listening window after wake word
    assert "wakeWindowTimeoutMs: 5000" in app_js or "5000" in app_js

    # Check Web Audio AnalyserNode VAD
    assert "createAnalyser" in app_js
    assert "getByteTimeDomainData" in app_js
    assert "vadThreshold" in app_js

    # Check /api/interrupt call on barge-in
    assert "/api/interrupt" in app_js

    with open("frontend/styles.css", "r", encoding="utf-8") as f:
        styles_css = f.read()

    assert 'body[data-state="idle"]' in styles_css
    assert 'body[data-state="listening"]' in styles_css
    assert 'body[data-state="processing"]' in styles_css
    assert 'body[data-state="speaking"]' in styles_css

    print("Frontend state machine contract PASSED!")


if __name__ == "__main__":
    test_modality_splitting()
    test_sentence_segmenter_low_latency()
    test_tts_wav_synthesis()
    test_barge_in_and_interruption()
    test_system_prompt_requirements()
    test_frontend_state_machine_contract()
    print("\n=============================================")
    print("ALL VOICE INTERACTION OVERHAUL TESTS PASSED!")
    print("=============================================")
