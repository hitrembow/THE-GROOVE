"""Generate held-out layered evaluation audio from human-verified source onsets."""
import argparse
import csv
import json
import math
import random
import statistics
import struct
import subprocess
import wave
from pathlib import Path

from classify import load_split
from common import DATA, read_csv, read_wav, resolve_audio, resample, write_csv

RATE = 44100


def create(split_path, annotations, output):
    rows = {r["ruta_relativa"]: r for r in load_split(split_path) if r["split"] == "test"}
    annotated = read_csv(annotations)
    if not annotated:
        raise ValueError("No verified onset annotations")
    clips = []
    seen = set()
    for r in annotated:
        relative = r["ruta_relativa"]
        if relative in seen or relative not in rows or r["verified"] != "yes":
            raise ValueError("Each annotated recording must be unique, verified and test-only")
        seen.add(relative)
        rate, samples = read_wav(resolve_audio(relative))
        onset = int(r["onset_frame"])
        if onset < 0 or onset >= len(samples):
            raise ValueError("Onset outside source audio")
        samples = resample(samples, rate, RATE)
        onset = round(onset * RATE / rate)
        clips.append((rows[relative], samples, onset))
    if len(clips) < 2:
        raise ValueError("At least two independent verified test recordings required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    random.Random(147).shuffle(clips)
    # Source onsets are manually annotated, not inferred from insertion time.
    frames = int((len(clips) * .8 + 2.) * RATE)
    if frames > RATE * 60:
        raise ValueError("Mixture exceeds the baseline's 60-second input limit")
    mix = [0.] * frames
    events = []
    for i, (row, samples, onset) in enumerate(clips):
        desired = int((.5 + i*.8)*RATE)
        layers = [(row, samples, onset, False, 0, .35),
                  (row, samples, onset, True, int(.12*RATE), .07)]
        other, other_samples, other_onset = clips[(i+1) % len(clips)]
        layers.append((other, other_samples, other_onset, False, int(.03*RATE), .25))
        for event, audio, event_onset, ghost, extra, gain in layers:
            at = desired + extra - event_onset
            if at < 0:
                raise ValueError("Annotated source has excessive leading silence")
            for j, value in enumerate(audio):
                if at+j >= frames:
                    break
                mix[at+j] += gain*value
            events.append({"onset_frame": desired+extra, "instrumento": event["instrumento"],
                           "ghost": int(ghost), "source": event["ruta_relativa"]})
    peak = max(map(abs, mix), default=0.)
    if peak == 0:
        raise ValueError("Silent evaluation mixture")
    gain = min(1., .95/peak)
    with wave.open(str(output / "mixture.wav"), "wb") as w:
        w.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        w.writeframes(b"".join(struct.pack("<h", max(-32768, min(32767, round(x*gain*32767)))) for x in mix))
    write_csv(output / "ground_truth.csv", ["onset_frame", "instrumento", "ghost", "source"], events)
    print("Held-out evaluation mixture and onset truth:", output)


def measure(truth, predicted):
    # Closest-first one-to-one pairing with a fixed 50 ms tolerance.
    pairs = sorted((abs(int(t["onset_frame"])-p), i, j)
                   for i, t in enumerate(truth) for j, p in enumerate(predicted)
                   if abs(int(t["onset_frame"])-p) <= RATE*.05)
    used_truth, used_pred, errors = set(), set(), []
    ghost_matched = 0
    for distance, i, j in pairs:
        if i not in used_truth and j not in used_pred:
            used_truth.add(i); used_pred.add(j)
            errors.append(distance * 1000 / RATE)
            ghost_matched += int(truth[i]["ghost"])
    ghosts = sum(int(t["ghost"]) for t in truth)
    return {"true_events": len(truth), "predicted_events": len(predicted), "matched": len(errors),
            "precision": len(errors)/len(predicted) if predicted else 0.,
            "recall": len(errors)/len(truth) if truth else 0.,
            "median_absolute_error_ms": statistics.median(errors) if errors else None,
            "ghost_recall": ghost_matched/ghosts if ghosts else None}


def evaluate(mixture, truth_file, baseline, candidate_file, output):
    rate, x = read_wav(mixture)
    truth = read_csv(truth_file)
    if rate != RATE or not truth or not 8 <= len(x) <= RATE * 60:
        raise ValueError("Expected 44.1 kHz mixture up to 60 seconds and nonempty ground truth")
    if any(int(row["onset_frame"]) < 0 or int(row["onset_frame"]) >= len(x) or row["ghost"] not in ("0", "1")
           for row in truth):
        raise ValueError("Invalid ground truth")
    payload = struct.pack("<I", len(x)) + struct.pack("<" + "f"*len(x), *x) * 2
    result = subprocess.run([baseline, "--detect-default"], input=payload, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, check=True).stdout
    if len(result) < 4:
        raise ValueError("Invalid baseline output")
    count = struct.unpack_from("<I", result)[0]
    if len(result) != 4+4*count:
        raise ValueError("Invalid baseline output size")
    positions = list(struct.unpack_from("<" + "I"*count, result, 4))
    results = {"baseline": measure(truth, positions),
               "candidate": "not provided; centroid classifier is not an onset detector"}
    if candidate_file:
        events = read_csv(candidate_file)
        positions = [int(x["onset_frame"]) for x in events]
        if any(p < 0 or p >= len(x) for p in positions):
            raise ValueError("Candidate onset outside mixture")
        results["candidate"] = measure(truth, positions)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("create")
    c.add_argument("--split", default=str(DATA / "splits.csv"))
    c.add_argument("--annotations", required=True)
    c.add_argument("--output", default=str(DATA / "eval_timing"))
    e = sub.add_parser("evaluate")
    e.add_argument("--mixture", required=True)
    e.add_argument("--truth", required=True)
    e.add_argument("--baseline", required=True)
    e.add_argument("--candidate-onsets")
    e.add_argument("--output", default=str(DATA / "timing_metrics.json"))
    a = p.parse_args()
    if a.command == "create":
        create(a.split, a.annotations, a.output)
    else:
        evaluate(a.mixture, a.truth, a.baseline, a.candidate_onsets, a.output)


if __name__ == "__main__":
    main()
