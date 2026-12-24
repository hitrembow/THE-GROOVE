"""Reproducible synthetic percussion with exact ground truth (stdlib only, research only).

Two products, both written under research/synth_ab/data/ (git-ignored):
  train_oneshots/  one-shot hits + variations for TRAIN augmentation of model B only.
  eval_timing/     multilayer loops with ghost notes/overlaps for TIMING/overlap measurement only.
Nothing here may enter validation or the real-audio classification test.
"""
import argparse
import csv
import json
import math
import random
import struct
import wave
from pathlib import Path

RATE = 44100
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
INSTRUMENTS = ("conga", "bongo", "shaker", "hi_hat", "cowbell", "claves", "timbale")
# timbale is generated for completeness but has no real training class, so model B never uses it.
TRUTH_FIELDS = ["file", "instrument", "stroke", "onset_ms", "onset_sample", "duration_ms",
                "amplitude", "seed", "role"]
LOOP_FIELDS = ["instrument", "stroke", "onset_ms", "onset_sample", "duration_ms", "amplitude", "role"]


def partials(freqs, amps, taus, glide=0., glide_tau=.02, length=1.):
    """Decaying sine modes with an optional exponential pitch glide; all start at the same sample."""
    n = int(length * RATE)
    out = [0.] * n
    dt = 1. / RATE
    for f, a, tau in zip(freqs, amps, taus):
        phase, env, g = 0., a, glide
        decay, gdecay = math.exp(-dt / tau), math.exp(-dt / glide_tau)
        for i in range(int(min(n, tau * 9 * RATE))):
            out[i] += env * math.sin(phase)
            phase += 2 * math.pi * f * (1 + g) * dt
            env *= decay
            g *= gdecay
    return out


def noise_burst(rng, length, tau, attack=.0015, hp=0., lp=0.):
    """Decaying white noise with optional one-pole high/low-pass cut-offs in Hz."""
    out = []
    lo = hi = 0.
    a_lp = 1 - math.exp(-2 * math.pi * lp / RATE) if lp else 1.
    a_hp = 1 - math.exp(-2 * math.pi * hp / RATE) if hp else 0.
    for i in range(int(length * RATE)):
        t = i / RATE
        env = min(1., t / attack) * math.exp(-t / tau)
        lo += a_lp * (rng.uniform(-1, 1) - lo)
        v = lo
        if hp:
            hi += a_hp * (v - hi)
            v -= hi
        out.append(v * env)
    return out


def add(dst, src, at=0, gain=1.):
    for i, v in enumerate(src):
        if at + i < len(dst):
            dst[at + i] += gain * v


def render_conga(rng, stroke):
    f0 = rng.choice([rng.uniform(190, 260), rng.uniform(260, 340), rng.uniform(340, 440)])
    tau0 = {"open": rng.uniform(.14, .26), "slap": rng.uniform(.07, .13),
            "muffled": rng.uniform(.03, .06), "bass": rng.uniform(.18, .3)}[stroke]
    if stroke == "bass":
        f0 *= .6
    ratios = [1., rng.uniform(1.5, 1.65), rng.uniform(2.05, 2.25), rng.uniform(2.6, 2.8)]
    x = partials([f0 * r for r in ratios], [1., .45, .22, .1],
                 [tau0, tau0 * .6, tau0 * .4, tau0 * .3], glide=rng.uniform(.03, .09),
                 length=min(.8, tau0 * 7))
    if stroke == "slap":
        add(x, noise_burst(rng, .06, .008, .0005, hp=1200, lp=5000), 0, rng.uniform(.5, .9))
    else:
        add(x, noise_burst(rng, .03, .005, .0005, hp=500, lp=3000), 0, rng.uniform(.15, .35))
    return x


def render_bongo(rng, stroke):
    f0 = rng.choice([rng.uniform(300, 420), rng.uniform(420, 620)])
    tau0 = {"open": rng.uniform(.08, .16), "slap": rng.uniform(.04, .08),
            "muffled": rng.uniform(.02, .04)}[stroke]
    ratios = [1., rng.uniform(1.55, 1.7), rng.uniform(2.2, 2.4)]
    x = partials([f0 * r for r in ratios], [1., .4, .15], [tau0, tau0 * .55, tau0 * .35],
                 glide=rng.uniform(.02, .06), length=min(.6, tau0 * 7))
    add(x, noise_burst(rng, .04, .005, .0005, hp=1500, lp=6000), 0, .8 if stroke == "slap" else .25)
    return x


def render_shaker(rng, stroke):
    x = [0.] * int(.5 * RATE)
    for g in range({"single": 1, "double": 2, "shake": 3}[stroke]):
        grain = noise_burst(rng, .22, rng.uniform(.03, .08), rng.uniform(.001, .003),
                            hp=rng.uniform(3000, 6000), lp=rng.uniform(9000, 14000))
        add(x, grain, int(g * rng.uniform(.04, .075) * RATE), 1. - .25 * g)
    return x


def render_hi_hat(rng, stroke):
    base = rng.uniform(280, 420)
    tau = {"closed": rng.uniform(.025, .05), "open": rng.uniform(.18, .35),
           "pedal": rng.uniform(.012, .025)}[stroke]
    x = partials([base * r for r in (2., 3., 4.16, 5.43, 6.79, 8.21)], [1.] * 6, [tau] * 6,
                 length=min(1., tau * 8))
    metal = [x[i] - x[i - 1] if i else x[i] for i in range(len(x))]  # crude high-pass
    add(metal, noise_burst(rng, len(x) / RATE, tau, .0005, hp=6000, lp=15000), 0, 1.2)
    return metal


def render_cowbell(rng, stroke):
    f1 = rng.uniform(520, 600)
    f2 = f1 * rng.uniform(1.48, 1.51)
    slow = rng.uniform(.12, .25) * (.4 if stroke == "muted" else 1.)
    x = partials([f1, f2, f1 * 2.01, f2 * 2.02], [1., .9, .35, .25],
                 [slow, slow, slow * .4, slow * .4], length=min(.8, slow * 7))
    add(x, noise_burst(rng, .02, .004, .0003, hp=2000, lp=8000), 0, .3)
    return x


def render_claves(rng, stroke):
    f = rng.uniform(2000, 3300)
    tau = rng.uniform(.02, .05)
    x = partials([f, f * 2.4], [1., .3], [tau, tau * .5], length=.3)
    add(x, noise_burst(rng, .01, .002, .0002, hp=3000), 0, .25)
    return x


def render_timbale(rng, stroke):
    f0 = rng.uniform(300, 520)
    tau = rng.uniform(.08, .2)
    x = partials([f0, f0 * 1.6, f0 * 2.3], [1., .5, .25], [tau, tau * .6, tau * .4],
                 glide=.03, length=min(.7, tau * 7))
    if stroke == "rim":
        add(x, noise_burst(rng, .15, .03, .0003, hp=2500, lp=9000), 0, .8)
    return x


RENDERERS = {"conga": (render_conga, ("open", "slap", "muffled", "bass")),
             "bongo": (render_bongo, ("open", "slap", "muffled")),
             "shaker": (render_shaker, ("single", "double", "shake")),
             "hi_hat": (render_hi_hat, ("closed", "open", "pedal")),
             "cowbell": (render_cowbell, ("open", "muted")),
             "claves": (render_claves, ("hit",)),
             "timbale": (render_timbale, ("open", "rim"))}


def room(rng, x):
    """Small deterministic early reflections to vary the acoustic path."""
    y = list(x)
    for _ in range(rng.randint(1, 3)):
        add(y, x, int(rng.uniform(.003, .02) * RATE), rng.uniform(.04, .2))
    return y


def hit(rng, instrument, stroke=None, amplitude=None):
    renderer, strokes = RENDERERS[instrument]
    stroke = stroke or rng.choice(strokes)
    x = room(rng, renderer(rng, stroke))
    peak = max(map(abs, x)) or 1.
    amplitude = amplitude if amplitude is not None else rng.uniform(.15, .95)
    return stroke, [v * amplitude / peak for v in x]


def duration_ms(x, onset):
    """Time from onset until the signal last exceeds -60 dB of its own peak."""
    peak = max(map(abs, x)) or 1.
    last = max((i for i, v in enumerate(x) if abs(v) >= peak * 1e-3), default=0)
    return (last - onset) * 1000. / RATE


def write_wav(path, x):
    if max(map(abs, x)) >= 1.:
        raise ValueError("Synthetic clip clips; reduce amplitude")
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        w.writeframes(b"".join(struct.pack("<h", round(v * 32767)) for v in x))


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def generate_train(out, per_class, seed):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, instrument in enumerate(INSTRUMENTS):
        for i in range(per_class):
            s = seed + k * 100000 + i
            rng = random.Random(s)
            stroke, x = hit(rng, instrument)
            onset = int(rng.uniform(.005, .04) * RATE)
            clip = [0.] * (onset + len(x))
            add(clip, x, onset)
            level = 10 ** (rng.uniform(-62, -48) / 20)
            add(clip, [rng.gauss(0, level) for _ in clip])
            name = f"{instrument}_{i:03d}.wav"
            write_wav(out / name, clip)
            rows.append({"file": name, "instrument": instrument, "stroke": stroke,
                         "onset_ms": round(onset * 1000. / RATE, 4), "onset_sample": onset,
                         "duration_ms": round(duration_ms(clip, onset), 3),
                         "amplitude": round(max(map(abs, x)), 5), "seed": s, "role": "train_only"})
    write_csv(out / "truth.csv", TRUTH_FIELDS, rows)
    return rows


# 16-step patterns per instrument; ghost notes are inserted off the 16th grid.
PATTERNS = {"conga": "1001001010010010", "bongo": "0010100100101001", "shaker": "1111111111111111",
            "hi_hat": "0010001000100010", "cowbell": "1000100010001000", "claves": "1001001000101000"}
GHOST_INSTRUMENTS = ("conga", "bongo")


def generate_loop(out, name, seed, bpm, bars=4):
    rng = random.Random(seed)
    step = 60. / bpm / 4
    n = int((bars * 16 * step + 1.2) * RATE)
    mix = [rng.gauss(0, 10 ** (-60 / 20)) for _ in range(n)]
    events = []

    def place(instrument, t, amplitude, role, stroke=None):
        stroke, x = hit(rng, instrument, stroke, amplitude)
        at = int(round(t * RATE))
        if at + len(x) >= n:
            return
        add(mix, x, at)
        events.append({"instrument": instrument, "stroke": stroke, "onset_ms": round(at * 1000. / RATE, 4),
                       "onset_sample": at, "duration_ms": round(duration_ms(x, 0), 3),
                       "amplitude": amplitude, "role": role})

    for instrument, pattern in PATTERNS.items():
        for bar in range(bars):
            for s, c in enumerate(pattern):
                t = .25 + (bar * 16 + s) * step + rng.uniform(-.004, .004)
                if c == "1":
                    place(instrument, t, rng.uniform(.4, .8), "main")
                elif instrument in GHOST_INSTRUMENTS and rng.random() < .35:
                    # Ghost: >=16 dB below mains, off the 16th grid.
                    place(instrument, t + rng.uniform(.3, .6) * step, rng.uniform(.04, .08), "ghost")
    # Explicit overlaps: a conga layered with a hat/cowbell 2-8 ms apart, and a bongo flam.
    for bar in range(bars):
        t = .25 + (bar * 16 + 8) * step + .5 * step
        place("conga", t, rng.uniform(.5, .8), "overlap_main", "open")
        place(rng.choice(("hi_hat", "cowbell")), t + rng.uniform(.002, .008), rng.uniform(.3, .6), "overlap_layer")
        place("bongo", t + 3 * step, rng.uniform(.5, .7), "flam_main", "open")
        place("bongo", t + 3 * step + rng.uniform(.012, .03), rng.uniform(.04, .08), "flam_ghost", "muffled")
    events.sort(key=lambda e: e["onset_sample"])
    peak = max(map(abs, mix))
    gain = .9 / peak if peak > .9 else 1.
    write_wav(Path(out) / f"{name}.wav", [v * gain for v in mix])
    for e in events:
        e["amplitude"] = round(e["amplitude"] * gain, 5)
    write_csv(Path(out) / f"{name}.truth.csv", LOOP_FIELDS, events)
    return {"name": name, "bpm": bpm, "events": len(events), "seed": seed}


def generate_timing(out, seed):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    loops = [generate_loop(out, f"loop_{bpm}", seed + i, bpm) for i, bpm in enumerate((96, 110, 124))]
    (out / "manifest.json").write_text(json.dumps(
        {"role": "timing_and_overlap_only", "never_for_classification": True, "loops": loops}, indent=2) + "\n")
    return loops


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=str(DATA))
    p.add_argument("--per-class", type=int, default=60)
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    out = Path(a.out)
    rows = generate_train(out / "train_oneshots", a.per_class, a.seed)
    loops = generate_timing(out / "eval_timing", a.seed + 7)
    print(f"train one-shots: {len(rows)}; eval_timing loops: {len(loops)} -> {out}")


if __name__ == "__main__":
    main()
