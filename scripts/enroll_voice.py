"""
Interactive Microphone Speaker Enrollment Utility for Mark.
Captures short English voice samples from your default microphone and saves your
speaker verification profile to data/voice_profile.json.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import sounddevice as sd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.voice import VoiceProfileStore, SpeechVAD, NoiseSuppressor, voice_pipeline_config


def main():
    parser = argparse.ArgumentParser(description="Enroll primary speaker voice profile for Mark")
    parser.add_argument("--name", default="Primary User", help="Speaker display name")
    parser.add_argument("--clips", type=int, default=3, help="Number of short speech clips to record")
    parser.add_argument("--seconds", type=float, default=3.5, help="Duration of each recording clip")
    parser.add_argument("--clear", action="store_true", help="Clear existing voice profile")
    args = parser.parse_args()

    store = VoiceProfileStore(voice_pipeline_config)
    if args.clear:
        store.clear()
        print("[Enroll] Cleared existing voice profile.")
        return

    sr = voice_pipeline_config.sample_rate
    vad = SpeechVAD(voice_pipeline_config)
    suppressor = NoiseSuppressor(voice_pipeline_config)
    prompts = [
        "Hey Mark, what is on my schedule today and how is the weather looking?",
        "Mark, please create a project status report and summarize the latest benchmarks.",
        "Hey Mark, stop playback and switch the database engine to PostgreSQL.",
    ]

    samples = []
    print(f"=== Mark Speaker Enrollment ({args.clips} clips x {args.seconds}s @ {sr} Hz) ===")
    for idx in range(args.clips):
        sample_prompt = prompts[idx % len(prompts)]
        input(f"\nPress Enter and speak Clip {idx + 1}/{args.clips} clearly in English:\n  \"{sample_prompt}\"")
        print("[Recording...] Speak now.")
        rec = sd.rec(int(args.seconds * sr), samplerate=sr, channels=1, dtype="float32")
        sd.wait()
        wav = rec.flatten()
        v = vad.analyze(wav, sample_rate=sr)
        if not v.is_speech:
            print(f"[Warn] Clip {idx + 1} rejected by VAD ({v.reason}). Using raw clean check or retry recommended.")
        clean = suppressor.suppress(wav, sample_rate=sr).audio
        samples.append(clean)
        print(f"[Captured] Clip {idx + 1} RMS={v.rms:.4f}, speech_band={v.speech_band_ratio:.2f}")

    summary = store.enroll(samples, sample_rate=sr, speaker_name=args.name)
    print(f"\n[OK] Enrolled voice profile for '{summary['speaker_name']}' ({summary['sample_count']} clips, threshold={summary['threshold']}).")
    print(f"Saved to: {store.profile_path}")


if __name__ == "__main__":
    main()
