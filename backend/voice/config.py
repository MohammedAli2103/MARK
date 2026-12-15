"""
Configuration settings for Mark's multi-stage voice interaction pipeline.
Avoids hardcoded microphone assumptions by loading tunable environment & persisted settings.
"""

from dataclasses import dataclass, asdict
import json
import os
from pathlib import Path
from typing import Any, Dict


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    val = os.environ.get(name)
    if val is None or not val.strip():
        return default
    try:
        return float(val.strip())
    except ValueError:
        return default


@dataclass
class VoicePipelineConfig:
    sample_rate: int = 16000

    # Stage 1: VAD & Non-Speech Rejection
    vad_energy_min: float = _env_float("VOICE_VAD_ENERGY_MIN", 0.010)
    vad_speech_band_ratio_min: float = _env_float("VOICE_VAD_SPEECH_BAND_MIN", 0.42)
    vad_spectral_flatness_max: float = _env_float("VOICE_VAD_FLATNESS_MAX", 0.50)
    vad_tonality_max: float = _env_float("VOICE_VAD_TONALITY_MAX", 0.65)
    vad_modulation_cv_min: float = _env_float("VOICE_VAD_MODULATION_CV_MIN", 0.16)

    # Stage 2: Noise Suppression
    noise_suppression_enabled: bool = _env_bool("VOICE_NOISE_SUPPRESSION", True)
    highpass_cutoff_hz: float = _env_float("VOICE_HIGHPASS_HZ", 85.0)
    noise_subtract_alpha: float = _env_float("VOICE_NOISE_ALPHA", 1.6)

    # Stage 3: Speaker Verification
    speaker_verification_enabled: bool = _env_bool("VOICE_SPEAKER_VERIFY", True)
    speaker_similarity_threshold: float = _env_float("VOICE_SPEAKER_THRESHOLD", 0.72)
    speaker_negative_margin: float = _env_float("VOICE_SPEAKER_NEG_MARGIN", 0.04)
    speaker_profile_path: str = os.environ.get(
        "VOICE_PROFILE_PATH",
        str(Path(__file__).resolve().parent.parent.parent / "data" / "voice_profile.json"),
    )
    require_enrolled_speaker: bool = _env_bool("VOICE_REQUIRE_ENROLLED_SPEAKER", False)

    # Stage 4: Language Identification
    language_id_enabled: bool = _env_bool("VOICE_LANGUAGE_ID", True)
    english_prob_min: float = _env_float("VOICE_ENGLISH_PROB_MIN", 0.65)
    mixed_hindi_ratio_max: float = _env_float("VOICE_MIXED_HINDI_MAX", 0.20)

    # Barge-in & State Policy
    barge_in_rms_threshold: float = _env_float("VOICE_BARGE_IN_RMS", 0.025)
    barge_in_debounce_sec: float = _env_float("VOICE_BARGE_IN_DEBOUNCE_SEC", 1.2)
    auto_listen_after_response: bool = _env_bool("VOICE_AUTO_LISTEN_AFTER_RESPONSE", False)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def load_with_overrides(cls, settings_path: str = "") -> "VoicePipelineConfig":
        cfg = cls()
        path = Path(settings_path) if settings_path else (
            Path(__file__).resolve().parent.parent.parent / "data" / "voice_settings.json"
        )
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    for k, v in data.items():
                        if hasattr(cfg, k):
                            setattr(cfg, k, v)
            except Exception:
                pass
        return cfg


voice_pipeline_config = VoicePipelineConfig.load_with_overrides()
