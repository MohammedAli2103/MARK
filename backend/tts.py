"""
Mark Backend TTS Adapter.
Re-exports the high-performance Kokoro-82M TTSEngine and modality-splitting pipeline.
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tts_engine import TTSEngine
from backend.engine import strip_code_and_math_for_tts, SentenceSegmenter
from backend.emotion import detect_emotion_style, get_emotion_profile, shape_text_for_emotion

__all__ = [
    "TTSEngine",
    "strip_code_and_math_for_tts",
    "SentenceSegmenter",
    "detect_emotion_style",
    "get_emotion_profile",
    "shape_text_for_emotion",
]
