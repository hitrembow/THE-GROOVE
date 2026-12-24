"""Deterministic pure/harmonic sub-bass notes used to measure Conga false positives (no audio committed)."""
import math
import struct
import wave
from pathlib import Path

SR = 44100
OUT = Path(__file__).resolve().parent / "data"
NOTES = [("sub45", 45, [1], 0, 2.5), ("sub55h", 55, [1, .5, .3, .15], 0, 2.5), ("b80h", 80, [1, .6, .4, .3, .2], 0, 3),
         ("b110h", 110, [1, .7, .5, .3], 0, 4), ("b150h", 150, [1, .6, .4], 0, 5),
         ("b200h", 200, [1, .6, .4, .3], 0, 6), ("k808", 50, [1], 1.5, 3)]


def note(f0, harmonics, fall, decay, seconds=.8):
    phase, out = 0., []
    for i in range(int(seconds * SR)):
        t = i / SR
        phase += 2 * math.pi * f0 * (1 + fall * math.exp(-t * 30)) / SR
        out.append(sum(a * math.sin(phase * (k + 1)) for k, a in enumerate(harmonics)) * math.exp(-t * decay) * min(1, t / .004))
    return [0.] * int(.1 * SR) + out


def main():
    OUT.mkdir(exist_ok=True)
    for name, f0, harmonics, fall, decay in NOTES:
        x = note(f0, harmonics, fall, decay)
        peak = max(abs(v) for v in x)
        with wave.open(str(OUT / f"{name}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(b"".join(struct.pack("<h", int(.7 * v / peak * 32000)) for v in x))


if __name__ == "__main__":
    main()
