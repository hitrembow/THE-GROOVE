"""Separates onset failures from label failures for ghost notes and overlapped layers.

Research only (no audio is committed). Truth comes from research/synth_ab eval_timing loops
(`python3 research/synth_ab/generate_synth_perc.py`). The synthetic set is used ONLY for onset/overlap
diagnosis, never for classification scoring. Every truth event is classified as:
  missed          no detection within tolerance (onset failure)
  label_ok        onset found and label family matches the truth instrument
  label_unknown   onset found but the label is Unclassified (label failure, not an onset failure)
  label_wrong     onset found with a different label
Missed events record the detector cause (`--onset-reject`: global/local threshold, min separation or no flux peak) and the the loudest simultaneous/neighbouring truth event, which tells
masking (a louder event within the analysis window) from a plain level threshold.
"""
import argparse
import collections
import csv
import io
import json
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_DIR = HERE.parent / "synth_ab" / "data" / "eval_timing"
FAMILY = {"conga": {"Conga", "HandDrum", "Hand drum"}, "bongo": {"Bongo", "HandDrum", "Hand drum"},
          "shaker": {"Shaker"}, "hihat": {"HiHat", "Hi-hat", "Open hat", "Closed hat", "OpenHat", "ClosedHat"},
          "hi_hat": {"HiHat", "Hi-hat", "Open hat", "Closed hat", "OpenHat", "ClosedHat"},
          "cowbell": {"Cowbell"}, "claves": {"Clave", "Claves"}, "timbale": {"Timbale"}}
UNLABELLED = {"Unclassified", "Unknown"}
MASK_WINDOW_MS = 30.


def read_rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def groove_rows(baseline, wav, bpm):
    out = subprocess.run([baseline, "--instrument-diagnostics", str(wav), str(bpm)], check=True,
                         capture_output=True, text=True).stdout
    return list(csv.DictReader(io.StringIO(out)))


def reject_rows(baseline, wav):
    out = subprocess.run([baseline, "--onset-reject", str(wav)], check=True, capture_output=True, text=True).stdout
    return [dict(r, sample=int(r["sample"]), ratio=float(r["ratio"]), needed=float(r["needed"]))
            for r in csv.DictReader(io.StringIO(out)) if r["kind"] == "rejected"]


def pair(truth, predicted, window):
    pairs = sorted((abs(t["sample"] - p["sample"]), i, j) for i, t in enumerate(truth)
                   for j, p in enumerate(predicted) if abs(t["sample"] - p["sample"]) <= window)
    used_t, used_p, result = set(), set(), {}
    for _, i, j in pairs:
        if i not in used_t and j not in used_p:
            used_t.add(i)
            used_p.add(j)
            result[i] = j
    return result, len(predicted) - len(used_p)


def diagnose(baseline, directory=DEFAULT_DIR, tolerance_ms=25., stage="raw"):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("never_for_classification") is not True:
        raise ValueError("Unexpected eval_timing manifest")
    per_role = collections.defaultdict(collections.Counter)
    masked = collections.defaultdict(lambda: collections.Counter())
    cause = collections.defaultdict(collections.Counter)
    missed_amp = collections.defaultdict(list)
    extra = 0
    for loop in manifest["loops"]:
        truth = [dict(r, sample=int(r["onset_sample"]), amp=float(r["amplitude"])) for r in
                 read_rows(directory / f"{loop['name']}.truth.csv")]
        rows = [r for r in groove_rows(baseline, directory / f"{loop['name']}.wav", loop["bpm"])
                if r["stage"] == stage]
        predicted = [dict(r, sample=int(r["sample"])) for r in rows]
        rate = 44100.
        paired, spurious = pair(truth, predicted, rate * tolerance_ms / 1000.)
        extra += spurious
        rejected = reject_rows(baseline, directory / f"{loop['name']}.wav")
        window = rate * MASK_WINDOW_MS / 1000.
        for i, t in enumerate(truth):
            role = t["role"]
            if i not in paired:
                per_role[role]["missed"] += 1
                missed_amp[role].append(t["amp"])
                louder = [o for k, o in enumerate(truth) if k != i and abs(o["sample"] - t["sample"]) <= window
                          and o["amp"] > t["amp"]]
                masked[role]["masked_by_louder_event" if louder else "isolated_low_level"] += 1
                near = [r for r in rejected if abs(r["sample"] - t["sample"]) <= rate * 15 / 1000.]
                if not near:
                    cause[role]["no_flux_peak"] += 1
                else:
                    best = max(near, key=lambda r: r["ratio"])
                    cause[role]["rejected_" + best["reason"]] += 1
                continue
            label = predicted[paired[i]]["instrument"]
            if label in UNLABELLED:
                per_role[role]["label_unknown"] += 1
            elif label in FAMILY.get(t["instrument"], set()):
                per_role[role]["label_ok"] += 1
            else:
                per_role[role]["label_wrong"] += 1
    result = {"stage": stage, "tolerance_ms": tolerance_ms, "unmatched_detections": extra, "roles": {}}
    for role, counts in sorted(per_role.items()):
        total = sum(counts.values())
        found = total - counts["missed"]
        result["roles"][role] = {
            "truth": total, "onset_found": found, "onset_recall": found / total,
            "label_ok": counts["label_ok"], "label_unknown": counts["label_unknown"],
            "label_wrong": counts["label_wrong"], "missed": counts["missed"],
            "missed_breakdown": dict(masked[role]),
            "missed_detector_cause": dict(cause[role]),
            "median_amplitude_missed": statistics.median(missed_amp[role]) if missed_amp[role] else None}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="Built groove_cli")
    parser.add_argument("--timing-dir", default=str(DEFAULT_DIR))
    parser.add_argument("--stage", choices=["raw", "isolated"], default="raw")
    parser.add_argument("--output")
    args = parser.parse_args()
    result = diagnose(args.baseline, args.timing_dir, stage=args.stage)
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
