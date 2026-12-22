#!/usr/bin/env python3
"""Generate a deterministic multi-utterance synthetic 16 kHz mono PCM16 WAV fixture."""
import argparse
import math
import pathlib
import struct
import wave


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--utterances", type=int, default=4)
    p.add_argument("--speech-ms", type=int, default=1200)
    p.add_argument("--silence-ms", type=int, default=600)
    p.add_argument("--sample-rate", type=int, default=16000)
    args = p.parse_args()

    sr = args.sample_rate
    speech_n = (sr * args.speech_ms) // 1000
    silence_n = (sr * args.silence_ms) // 1000
    samples = []

    for u in range(args.utterances):
        samples.extend([0] * silence_n)
        f1 = 220.0 + 40.0 * (u % 4)
        f2 = 440.0 + 60.0 * (u % 3)
        for i in range(speech_n):
            t = i / sr
            env = math.sin(math.pi * i / speech_n)
            val = 0.25 * env * (0.65 * math.sin(2 * math.pi * f1 * t) + 0.35 * math.sin(2 * math.pi * f2 * t))
            samples.append(max(-32767, min(32767, int(val * 32767.0))))
    samples.extend([0] * silence_n)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    print(f"Wrote {out_path} ({len(samples)/sr:.2f}s, {args.utterances} utterances)")


if __name__ == "__main__":
    main()
