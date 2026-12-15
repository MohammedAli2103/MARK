"""
Intelligent Multi-Stage Voice Pipeline Package for Mark.
Provides:
- Stage 1: Acoustic & Spectral Speech VAD (rejects fans, pure-tone rings, stationary noise)
- Stage 2: High-Pass + Spectral Subtraction Noise Suppression
- Stage 3: MFCC + Formant + F0 Speaker Verification & Profile Store
- Stage 4: Multilingual Language Identification (strict English command / Hindi rejection gate)
- Stage 5: Gated Whisper Speech Recognition
"""

from backend.voice.config import VoicePipelineConfig, voice_pipeline_config
from backend.voice.audio_pipeline import (
    VADResult,
    DenoiseResult,
    SpeakerVerifyResult,
    LanguageIDResult,
    PipelineEvaluation,
    SpeechVAD,
    NoiseSuppressor,
    SpeakerVerifier,
    VoiceProfileStore,
    LanguageIdentifier,
    VoiceIntelligencePipeline,
)

__all__ = [
    "VoicePipelineConfig",
    "voice_pipeline_config",
    "VADResult",
    "DenoiseResult",
    "SpeakerVerifyResult",
    "LanguageIDResult",
    "PipelineEvaluation",
    "SpeechVAD",
    "NoiseSuppressor",
    "SpeakerVerifier",
    "VoiceProfileStore",
    "LanguageIdentifier",
    "VoiceIntelligencePipeline",
]
