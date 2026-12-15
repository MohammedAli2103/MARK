"""
5-Stage Audio Processing & Verification Pipeline for Mark.
Stage 1: SpeechVAD — distinguishes human speech from fans, tones, ringtones, silence.
Stage 2: NoiseSuppressor — high-pass filter + spectral subtraction denoising.
Stage 3: SpeakerVerifier — MFCC/delta-MFCC + formant/F0 cosine speaker verification.
Stage 4: LanguageIdentifier — confident English verification (rejects Hindi/other/mixed).
Stage 5: VoiceIntelligencePipeline — gates Whisper transcription on Stages 1-4.
"""

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import signal
from scipy.fft import dct

from backend.voice.config import VoicePipelineConfig, voice_pipeline_config

logger = logging.getLogger("Mark.VoicePipeline")

# Common Romanized Hindi / Hinglish conversational tokens used to detect code-mixed speech
ROMANIZED_HINDI_TOKENS = {
    "kya", "hai", "hain", "nahi", "naa", "haan", "han", "accha", "acha", "achha",
    "bhai", "yaar", "beta", "beti", "mummy", "papa", "didi", "bhaiya", "sun", "suno",
    "karo", "kar", "karna", "karke", "kaise", "kaisa", "kaisi", "abhi", "chal", "chalo",
    "mera", "meri", "mere", "tera", "teri", "tere", "hum", "tum", "aap", "woh", "yeh",
    "kyunki", "theek", "thik", "ruko", "ruk", "bol", "bolo", "bolna", "khaana", "khana",
    "paani", "pani", "ghar", "kaam", "kahan", "kaha", "kaun", "kitna", "kitni", "bahut",
    "bohot", "thoda", "thodi", "mat", "bhi", "aur", "lekin", "par", "toh", "mein", "main",
    "hota", "hoti", "raha", "rahi", "rahe", "gaya", "gayi", "gaye", "namaste", "ji",
    "jaldi", "idhar", "udhar", "samjhe", "samjha", "batao", "bata", "sunao", "dekho",
    "dekh", "arrey", "arey", "waah", "kuch", "sab", "yahan", "wahan",
}

NON_LATIN_SCRIPT_RE = re.compile(r"[\u0900-\u097F\u0600-\u06FF\u4E00-\u9FFF\u0400-\u04FF]")


@dataclass
class VADResult:
    is_speech: bool
    confidence: float
    category: str  # speech | silence | stationary_fan_noise | tonal_ring_or_alarm | noise_or_music
    rms: float
    speech_band_ratio: float
    spectral_flatness: float
    peak_tonality: float
    modulation_cv: float
    reason: str


@dataclass
class DenoiseResult:
    audio: np.ndarray
    rms_before: float
    rms_after: float
    noise_reduction_db: float


@dataclass
class SpeakerVerifyResult:
    accepted: bool
    enrolled: bool
    similarity: float
    threshold: float
    reason: str


@dataclass
class LanguageIDResult:
    accepted: bool
    language: str
    probability: float
    transcript: str
    mixed_hindi_ratio: float
    reason: str


@dataclass
class PipelineEvaluation:
    accepted: bool
    rejected_stage: str  # "" if accepted, else vad | speaker | language | transcript
    reason: str
    transcript: str = ""
    vad: Optional[VADResult] = None
    denoise: Optional[DenoiseResult] = None
    speaker: Optional[SpeakerVerifyResult] = None
    language: Optional[LanguageIDResult] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accepted": self.accepted,
            "rejected_stage": self.rejected_stage,
            "reason": self.reason,
            "transcript": self.transcript,
            "vad": self.vad.__dict__ if self.vad else None,
            "speaker": self.speaker.__dict__ if self.speaker else None,
            "language": self.language.__dict__ if self.language else None,
        }


class SpeechVAD:
    """Stage 1: Spectral and temporal speech detector rejecting fans, ringtones, and stationary noise."""

    def __init__(self, config: Optional[VoicePipelineConfig] = None):
        self.cfg = config or voice_pipeline_config

    def analyze(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        noise_floor_rms: Optional[float] = None,
    ) -> VADResult:
        if audio is None or len(audio) < int(sample_rate * 0.08):
            return VADResult(False, 0.0, "silence", 0.0, 0.0, 1.0, 0.0, 0.0, "Audio buffer too short")

        wav = np.asarray(audio, dtype=np.float32).flatten()
        rms = float(np.sqrt(np.mean(wav ** 2)))
        floor = max(self.cfg.vad_energy_min, (noise_floor_rms or 0.0) * 1.6)
        if rms < floor:
            return VADResult(False, 0.0, "silence", rms, 0.0, 1.0, 0.0, 0.0, f"RMS {rms:.4f} below floor {floor:.4f}")

        # Frame-level modulation (20ms frames, 10ms hop)
        frame_len = max(160, int(sample_rate * 0.02))
        hop = max(80, int(sample_rate * 0.01))
        frame_rms_list: List[float] = []
        for start in range(0, len(wav) - frame_len + 1, hop):
            seg = wav[start : start + frame_len]
            frame_rms_list.append(float(np.sqrt(np.mean(seg ** 2))))

        if not frame_rms_list:
            frame_rms_list = [rms]
        frms = np.asarray(frame_rms_list, dtype=np.float32)
        mean_frms = float(np.mean(frms)) + 1e-8
        modulation_cv = float(np.std(frms) / mean_frms)

        # Frequency-domain spectral profile across 512-pt STFT frames
        nfft = min(512, len(wav))
        freqs, _, Zxx = signal.stft(wav, fs=sample_rate, nperseg=nfft, noverlap=nfft // 2)
        power = np.mean(np.abs(Zxx) ** 2, axis=1) + 1e-12

        band_all = (freqs >= 60.0) & (freqs <= (sample_rate / 2.0 - 100.0))
        band_speech = (freqs >= 280.0) & (freqs <= 3400.0)
        band_flat = (freqs >= 150.0) & (freqs <= 4200.0)

        total_p = float(np.sum(power[band_all])) + 1e-12
        speech_p = float(np.sum(power[band_speech]))
        speech_band_ratio = speech_p / total_p

        sub_power = power[band_flat]
        geom_mean = float(np.exp(np.mean(np.log(sub_power + 1e-12))))
        arith_mean = float(np.mean(sub_power)) + 1e-12
        spectral_flatness = geom_mean / arith_mean

        # Narrowband tonality (ratio of top 3 frequency bins to total power)
        sorted_p = np.sort(power[band_all])[::-1]
        peak_tonality = float(np.sum(sorted_p[:3]) / total_p)

        # Zero-crossing rate check
        zcr = float(np.mean(np.abs(np.diff(np.signbit(wav)))))

        # Rejection 1: Pure-tone ringtones / alarms (single/dual sinusoidal tones)
        if peak_tonality > self.cfg.vad_tonality_max:
            return VADResult(
                False, 0.1, "tonal_ring_or_alarm", rms, speech_band_ratio,
                spectral_flatness, peak_tonality, modulation_cv,
                f"Narrowband tonal signal detected (tonality={peak_tonality:.2f})",
            )

        # Rejection 2: Stationary broadband fan/HVAC noise (high flatness + steady envelope)
        if spectral_flatness > self.cfg.vad_spectral_flatness_max and modulation_cv < (self.cfg.vad_modulation_cv_min * 1.4):
            return VADResult(
                False, 0.12, "stationary_fan_noise", rms, speech_band_ratio,
                spectral_flatness, peak_tonality, modulation_cv,
                f"Stationary noise rejected (flatness={spectral_flatness:.2f}, cv={modulation_cv:.2f})",
            )

        if len(wav) >= int(sample_rate * 0.35) and modulation_cv < self.cfg.vad_modulation_cv_min:
            return VADResult(
                False, 0.15, "stationary_fan_noise", rms, speech_band_ratio,
                spectral_flatness, peak_tonality, modulation_cv,
                f"Unmodulated steady sound rejected (cv={modulation_cv:.2f})",
            )

        # Rejection 3: Speech band ratio / ZCR out of human vocal bounds
        if speech_band_ratio < self.cfg.vad_speech_band_ratio_min or zcr > 0.45:
            return VADResult(
                False, 0.2, "noise_or_music", rms, speech_band_ratio,
                spectral_flatness, peak_tonality, modulation_cv,
                f"Non-speech spectrum (speech_band={speech_band_ratio:.2f}, zcr={zcr:.2f})",
            )

        conf = min(
            1.0,
            0.35 * min(1.0, speech_band_ratio / 0.65)
            + 0.35 * max(0.0, 1.0 - spectral_flatness)
            + 0.30 * min(1.0, modulation_cv / 0.35),
        )
        return VADResult(
            True, round(conf, 3), "speech", rms,
            round(speech_band_ratio, 3), round(spectral_flatness, 3),
            round(peak_tonality, 3), round(modulation_cv, 3),
            "Speech detected",
        )


class NoiseSuppressor:
    """Stage 2: High-pass filtering and STFT spectral subtraction for stationary noise/fan reduction."""

    def __init__(self, config: Optional[VoicePipelineConfig] = None):
        self.cfg = config or voice_pipeline_config

    def suppress(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        noise_reference: Optional[np.ndarray] = None,
    ) -> DenoiseResult:
        wav = np.asarray(audio, dtype=np.float32).flatten()
        if len(wav) == 0:
            return DenoiseResult(wav, 0.0, 0.0, 0.0)

        rms_before = float(np.sqrt(np.mean(wav ** 2)))
        if not self.cfg.noise_suppression_enabled or len(wav) < 512:
            return DenoiseResult(wav, rms_before, rms_before, 0.0)

        # 1. 4th-order Butterworth high-pass filter to attenuate fan rumble & AC hum
        cutoff = min(self.cfg.highpass_cutoff_hz, (sample_rate * 0.4))
        sos = signal.butter(4, cutoff, btype="highpass", fs=sample_rate, output="sos")
        hp = signal.sosfilt(sos, wav).astype(np.float32)

        # 2. Spectral subtraction in STFT domain
        nfft = 512
        _, _, Zxx = signal.stft(hp, fs=sample_rate, nperseg=nfft, noverlap=384)
        mag = np.abs(Zxx)
        phase = np.angle(Zxx)

        if noise_reference is not None and len(noise_reference) >= nfft:
            ref_hp = signal.sosfilt(sos, np.asarray(noise_reference, dtype=np.float32).flatten())
            _, _, Z_ref = signal.stft(ref_hp, fs=sample_rate, nperseg=nfft, noverlap=384)
            noise_mag = np.mean(np.abs(Z_ref), axis=1, keepdims=True)
        else:
            # Estimate stationary background floor from quietest 25% percentile across time frames
            noise_mag = np.percentile(mag, 25, axis=1, keepdims=True)

        gain = np.maximum(0.08, 1.0 - self.cfg.noise_subtract_alpha * (noise_mag / (mag + 1e-8)))
        clean_Z = (mag * gain) * np.exp(1j * phase)
        _, clean = signal.istft(clean_Z, fs=sample_rate, nperseg=nfft, noverlap=384)
        clean = clean[: len(wav)].astype(np.float32)
        if len(clean) < len(wav):
            clean = np.pad(clean, (0, len(wav) - len(clean)))

        rms_after = float(np.sqrt(np.mean(clean ** 2)))
        reduction_db = 20.0 * np.log10((rms_before + 1e-7) / (rms_after + 1e-7))
        return DenoiseResult(clean, rms_before, rms_after, round(float(reduction_db), 2))


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank(sample_rate: int, nfft: int, n_mels: int = 26) -> np.ndarray:
    low_mel = _hz_to_mel(90.0)
    high_mel = _hz_to_mel(min(7600.0, sample_rate / 2.0 - 100.0))
    mel_points = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((nfft + 1) * hz_points / sample_rate).astype(int)

    fbank = np.zeros((n_mels, nfft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for k in range(left, min(center, fbank.shape[1])):
            fbank[m - 1, k] = (k - left) / max(1, center - left)
        for k in range(center, min(right, fbank.shape[1])):
            fbank[m - 1, k] = (right - k) / max(1, right - center)
    return fbank


class SpeakerVerifier:
    """
    Stage 3: Lightweight speaker embedding & verification combining
    MFCC/delta-MFCC formant envelope statistics + autocorrelation F0 pitch & spectral tilt.
    """

    def __init__(self, config: Optional[VoicePipelineConfig] = None):
        self.cfg = config or voice_pipeline_config
        self._fbank_cache: Dict[int, np.ndarray] = {}

    def _get_fbank(self, sr: int) -> np.ndarray:
        if sr not in self._fbank_cache:
            self._fbank_cache[sr] = _mel_filterbank(sr, 512, 26)
        return self._fbank_cache[sr]

    def extract_embedding(self, audio: np.ndarray, sample_rate: int = 16000) -> Optional[np.ndarray]:
        wav = np.asarray(audio, dtype=np.float32).flatten()
        if len(wav) < int(sample_rate * 0.20):
            return None

        # Normalize peak amplitude to remove distance/volume offset
        peak = float(np.max(np.abs(wav)))
        if peak < 1e-4:
            return None
        wav = wav / peak

        # Pre-emphasis
        pre = np.append(wav[0], wav[1:] - 0.97 * wav[:-1]).astype(np.float32)
        frame_len = int(0.025 * sample_rate)
        hop = int(0.010 * sample_rate)
        window = np.hamming(frame_len).astype(np.float32)

        frames = []
        f0_vals = []
        min_lag = max(2, int(sample_rate / 360.0))
        max_lag = max(min_lag + 1, int(sample_rate / 70.0))

        for start in range(0, len(pre) - frame_len + 1, hop):
            seg = pre[start : start + frame_len] * window
            e = float(np.mean(seg ** 2))
            if e < 1e-5:
                continue
            frames.append(seg)
            # Pitch F0 estimate via normalized autocorrelation on active frame
            raw_seg = wav[start : start + frame_len]
            ac = np.correlate(raw_seg, raw_seg, mode="full")[frame_len - 1 :]
            if len(ac) > max_lag and ac[0] > 1e-6:
                sub = ac[min_lag : min(max_lag, len(ac))]
                best_idx = int(np.argmax(sub))
                if sub[best_idx] / ac[0] > 0.32:
                    f0_vals.append(float(sample_rate / (min_lag + best_idx)))

        if len(frames) < 4:
            return None

        mat = np.stack(frames, axis=0)
        spec = np.abs(np.fft.rfft(mat, n=512)) ** 2
        fbank = self._get_fbank(sample_rate)
        mel_e = np.log(np.maximum(1e-8, spec @ fbank.T))
        mfcc_all = dct(mel_e, type=2, axis=1, norm="ortho")[:, 1:19]  # 18 static MFCCs (skip C0)
        delta = np.diff(mfcc_all, axis=0, prepend=mfcc_all[:1])

        mfcc_mean = np.mean(mfcc_all, axis=0)
        mfcc_std = np.std(mfcc_all, axis=0)
        delta_mean = np.mean(delta, axis=0)

        # Pitch & glottal slope summary scaled cleanly into embedding space
        f0_arr = np.asarray(f0_vals, dtype=np.float32) if f0_vals else np.array([150.0], dtype=np.float32)
        f0_norm = (float(np.median(f0_arr)) - 150.0) / 80.0
        f0_spread = float(np.std(f0_arr)) / 50.0

        # Spectral centroid & glottal slope (low vs mid energy)
        freqs = np.fft.rfftfreq(512, d=1.0 / sample_rate)
        mean_spec = np.mean(spec, axis=0) + 1e-9
        centroid = float(np.sum(freqs * mean_spec) / np.sum(mean_spec)) / 2000.0
        low_e = float(np.sum(mean_spec[(freqs >= 80) & (freqs < 500)]))
        mid_e = float(np.sum(mean_spec[(freqs >= 500) & (freqs < 2500)])) + 1e-9
        tilt = np.tanh(np.log10((low_e + 1e-9) / mid_e))

        # Balance vocal-tract MFCC envelope and pitch/glottal prosody equally after sub-normalization
        mfcc_sub = np.concatenate([mfcc_mean, mfcc_std * 0.5, delta_mean * 0.5]).astype(np.float32)
        mfcc_sub = mfcc_sub / max(float(np.linalg.norm(mfcc_sub)), 1e-6)
        prosody_vec = np.array([f0_norm * 1.6, f0_spread * 0.6, centroid * 1.2, tilt * 1.4], dtype=np.float32)
        prosody_sub = prosody_vec / max(float(np.linalg.norm(prosody_vec)), 1e-6)
        emb = np.concatenate([mfcc_sub * 0.65, prosody_sub * 0.75]).astype(np.float32)
        norm = float(np.linalg.norm(emb))
        if norm < 1e-8:
            return None
        return emb / norm

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom < 1e-9:
            return 0.0
        return float(np.dot(a, b) / denom)


class VoiceProfileStore:
    """Manages enrolled speaker profile persistence and confidence-gated verification."""

    def __init__(self, config: Optional[VoicePipelineConfig] = None, verifier: Optional[SpeakerVerifier] = None):
        self.cfg = config or voice_pipeline_config
        self.verifier = verifier or SpeakerVerifier(self.cfg)
        self.profile_path = Path(self.cfg.speaker_profile_path)
        self._lock = threading.RLock()
        self._profile: Optional[Dict[str, Any]] = None
        self._load()

    def _load(self) -> None:
        with self._lock:
            if self.profile_path.is_file():
                try:
                    data = json.loads(self.profile_path.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and data.get("centroid"):
                        self._profile = data
                except Exception as exc:
                    logger.warning("Failed to load voice profile %s: %s", self.profile_path, exc)
                    self._profile = None

    @property
    def is_enrolled(self) -> bool:
        with self._lock:
            return bool(self._profile and self._profile.get("centroid"))

    def get_summary(self) -> Dict[str, Any]:
        with self._lock:
            if not self._profile:
                return {"enrolled": False, "speaker_name": None, "sample_count": 0, "threshold": self.cfg.speaker_similarity_threshold}
            return {
                "enrolled": True,
                "speaker_name": self._profile.get("speaker_name", "Primary User"),
                "sample_count": int(self._profile.get("sample_count", 0)),
                "threshold": float(self._profile.get("threshold", self.cfg.speaker_similarity_threshold)),
                "updated_at": self._profile.get("updated_at"),
                "negative_samples": len(self._profile.get("negative_centroids", [])),
            }

    def enroll(
        self,
        samples: List[np.ndarray],
        sample_rate: int = 16000,
        speaker_name: str = "Primary User",
        negative_samples: Optional[List[np.ndarray]] = None,
        threshold_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        embs = []
        for s in samples:
            e = self.verifier.extract_embedding(s, sample_rate)
            if e is not None:
                embs.append(e)
        if not embs:
            raise ValueError("No valid voiced speech segments provided for speaker enrollment.")

        centroid = np.mean(np.stack(embs, axis=0), axis=0)
        centroid = centroid / max(float(np.linalg.norm(centroid)), 1e-8)

        neg_vecs = []
        for ns in (negative_samples or []):
            ne = self.verifier.extract_embedding(ns, sample_rate)
            if ne is not None:
                neg_vecs.append(ne.tolist())

        thresh = float(threshold_override if threshold_override is not None else self.cfg.speaker_similarity_threshold)
        profile = {
            "speaker_name": speaker_name,
            "sample_count": len(embs),
            "threshold": thresh,
            "centroid": centroid.tolist(),
            "negative_centroids": neg_vecs,
            "updated_at": time.time(),
        }
        with self._lock:
            self._profile = profile
            self.profile_path.parent.mkdir(parents=True, exist_ok=True)
            self.profile_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
        return self.get_summary()

    def clear(self) -> None:
        with self._lock:
            self._profile = None
            if self.profile_path.is_file():
                try:
                    self.profile_path.unlink()
                except OSError:
                    pass

    def verify(self, audio: np.ndarray, sample_rate: int = 16000) -> SpeakerVerifyResult:
        if not self.cfg.speaker_verification_enabled:
            return SpeakerVerifyResult(True, self.is_enrolled, 1.0, 0.0, "Speaker verification disabled")

        with self._lock:
            profile = dict(self._profile) if self._profile else None

        if not profile or not profile.get("centroid"):
            if self.cfg.require_enrolled_speaker:
                return SpeakerVerifyResult(False, False, 0.0, self.cfg.speaker_similarity_threshold, "No enrolled user voice profile")
            return SpeakerVerifyResult(True, False, 0.0, self.cfg.speaker_similarity_threshold, "No profile enrolled yet; speaker verification skipped")

        emb = self.verifier.extract_embedding(audio, sample_rate)
        if emb is None:
            return SpeakerVerifyResult(False, True, 0.0, float(profile.get("threshold", self.cfg.speaker_similarity_threshold)), "Insufficient voiced frames for speaker check")

        centroid = np.asarray(profile["centroid"], dtype=np.float32)
        sim = self.verifier.cosine_similarity(emb, centroid)
        thresh = float(profile.get("threshold", self.cfg.speaker_similarity_threshold))

        # Optional negative margin against enrolled background speakers
        neg_max = -1.0
        for neg_raw in profile.get("negative_centroids", []):
            neg_vec = np.asarray(neg_raw, dtype=np.float32)
            neg_max = max(neg_max, self.verifier.cosine_similarity(emb, neg_vec))
        if neg_max > -0.5 and (sim - neg_max) < self.cfg.speaker_negative_margin:
            return SpeakerVerifyResult(
                False, True, round(sim, 3), thresh,
                f"Closer to non-enrolled speaker profile (user={sim:.2f}, other={neg_max:.2f})",
            )

        accepted = sim >= thresh
        reason = "Enrolled speaker verified" if accepted else f"Speaker mismatch (similarity={sim:.2f} < {thresh:.2f})"
        return SpeakerVerifyResult(accepted, True, round(sim, 3), thresh, reason)


class LanguageIdentifier:
    """
    Stage 4: Confident English language identification.
    Never forces language='en' on Whisper during detection; explicitly rejects Hindi,
    non-English, mixed-language (Hinglish/Devanagari), and low-confidence speech.
    """

    def __init__(
        self,
        config: Optional[VoicePipelineConfig] = None,
        lid_fn: Optional[Callable[[np.ndarray, int], Tuple[str, float, str]]] = None,
        whisper_model_provider: Optional[Callable[[], Any]] = None,
    ):
        self.cfg = config or voice_pipeline_config
        self.lid_fn = lid_fn
        self.whisper_model_provider = whisper_model_provider

    def _run_whisper_lid(self, audio: np.ndarray, sample_rate: int) -> Tuple[str, float, str]:
        if self.lid_fn is not None:
            return self.lid_fn(audio, sample_rate)

        wav = np.asarray(audio, dtype=np.float32).flatten()
        peak = float(np.max(np.abs(wav))) if len(wav) > 0 else 0.0
        if peak > 1e-4:
            wav = wav * (0.90 / peak)

        def _transcribe_lid_with(model_obj):
            if model_obj is None:
                return "unknown", 0.0, ""
            # IMPORTANT: language=None lets multilingual Whisper detect Hindi vs English honestly!
            segments, info = model_obj.transcribe(
                wav,
                language=None,
                beam_size=1,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            lang = str(getattr(info, "language", "unknown") or "unknown").lower()
            prob = float(getattr(info, "language_probability", 0.0) or 0.0)
            pieces = []
            for s in segments:
                if getattr(s, "no_speech_prob", 0.0) > 0.72:
                    continue
                pieces.append(s.text.strip())
            return lang, prob, " ".join(pieces).strip()

        if callable(self.whisper_model_provider):
            # If wired to Mark's WhisperLifecycleManager, guard against concurrent idle unload
            if getattr(self.whisper_model_provider, "__name__", "") == "get_whisper_model":
                try:
                    from backend.voice.whisper_manager import whisper_lifecycle_manager
                    with whisper_lifecycle_manager.use_model() as managed_model:
                        return _transcribe_lid_with(managed_model)
                except Exception:
                    pass
            return _transcribe_lid_with(self.whisper_model_provider())

        # Conservative fallback cannot verify language cleanly -> reject ambiguous audio in strict LID
        return "unknown", 0.0, ""

    def identify(self, audio: np.ndarray, sample_rate: int = 16000) -> LanguageIDResult:
        if not self.cfg.language_id_enabled:
            return LanguageIDResult(True, "en", 1.0, "", 0.0, "Language ID disabled")

        try:
            lang, prob, text = self._run_whisper_lid(audio, sample_rate)
        except Exception as exc:
            logger.warning("Language ID error: %s", exc)
            return LanguageIDResult(False, "unknown", 0.0, "", 0.0, f"Language detection unavailable: {exc}")

        if lang != "en" or prob < self.cfg.english_prob_min:
            return LanguageIDResult(
                False, lang, round(prob, 3), text, 0.0,
                f"Rejected non-English or low-confidence speech (lang={lang}, prob={prob:.2f})",
            )

        if text and NON_LATIN_SCRIPT_RE.search(text):
            return LanguageIDResult(
                False, lang, round(prob, 3), text, 1.0,
                "Rejected non-Latin / Devanagari script inside utterance",
            )

        words = re.findall(r"[a-zA-Z]+", text.lower())
        hindi_hits = [w for w in words if w in ROMANIZED_HINDI_TOKENS]
        hindi_ratio = (len(hindi_hits) / len(words)) if words else 0.0
        if hindi_hits and (hindi_ratio >= self.cfg.mixed_hindi_ratio_max or len(hindi_hits) >= 2):
            return LanguageIDResult(
                False, "hi-mixed", round(prob, 3), text, round(hindi_ratio, 3),
                f"Rejected mixed-language Hindi speech ({len(hindi_hits)} tokens: {hindi_hits[:4]})",
            )

        return LanguageIDResult(True, "en", round(prob, 3), text, round(hindi_ratio, 3), "Confident English speech")


class VoiceIntelligencePipeline:
    """
    Coordinates all 5 sequential verification stages before dispatching to Whisper/LLM.
    """

    def __init__(
        self,
        config: Optional[VoicePipelineConfig] = None,
        vad: Optional[SpeechVAD] = None,
        suppressor: Optional[NoiseSuppressor] = None,
        profile_store: Optional[VoiceProfileStore] = None,
        language_id: Optional[LanguageIdentifier] = None,
        transcribe_fn: Optional[Callable[[np.ndarray], str]] = None,
    ):
        self.cfg = config or voice_pipeline_config
        self.vad = vad or SpeechVAD(self.cfg)
        self.suppressor = suppressor or NoiseSuppressor(self.cfg)
        self.profile_store = profile_store or VoiceProfileStore(self.cfg)
        self.language_id = language_id or LanguageIdentifier(self.cfg)
        self.transcribe_fn = transcribe_fn

    def evaluate_audio(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        noise_floor_rms: Optional[float] = None,
        noise_reference: Optional[np.ndarray] = None,
        require_language_id: bool = True,
        run_stage5_transcribe: bool = True,
    ) -> PipelineEvaluation:
        # Stage 1: Acoustic & Spectral Speech VAD
        vad_res = self.vad.analyze(audio, sample_rate=sample_rate, noise_floor_rms=noise_floor_rms)
        if not vad_res.is_speech:
            return PipelineEvaluation(False, "vad", vad_res.reason, vad=vad_res)

        # Stage 2: High-Pass + Spectral Subtraction Noise Suppression
        denoise_res = self.suppressor.suppress(audio, sample_rate=sample_rate, noise_reference=noise_reference)
        clean_audio = denoise_res.audio

        # Stage 3: Enrolled Speaker Verification (if enrolled or strict)
        spk_res = self.profile_store.verify(clean_audio, sample_rate=sample_rate)
        if not spk_res.accepted:
            return PipelineEvaluation(
                False, "speaker", spk_res.reason,
                vad=vad_res, denoise=denoise_res, speaker=spk_res,
            )

        # Stage 4: English Language Identification
        lang_res: Optional[LanguageIDResult] = None
        if require_language_id:
            lang_res = self.language_id.identify(clean_audio, sample_rate=sample_rate)
            if not lang_res.accepted:
                return PipelineEvaluation(
                    False, "language", lang_res.reason,
                    vad=vad_res, denoise=denoise_res, speaker=spk_res, language=lang_res,
                )

        # Stage 5: Speech Recognition (reuse LID transcript if already decoded, else run transcribe_fn)
        transcript = (lang_res.transcript if lang_res else "").strip()
        if run_stage5_transcribe and self.transcribe_fn is not None and not transcript:
            try:
                transcript = str(self.transcribe_fn(clean_audio) or "").strip()
            except Exception as exc:
                return PipelineEvaluation(
                    False, "transcript", f"Speech transcription failed: {exc}",
                    vad=vad_res, denoise=denoise_res, speaker=spk_res, language=lang_res,
                )

        return PipelineEvaluation(
            True, "", "All voice intelligence stages passed",
            transcript=transcript,
            vad=vad_res, denoise=denoise_res, speaker=spk_res, language=lang_res,
        )
