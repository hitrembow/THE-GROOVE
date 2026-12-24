"""Evaluate local, labelled one-shots or inspect a local loop without uploading audio."""
import argparse
import collections
import csv
import io
import json
import subprocess
from pathlib import Path

from classify import load_split
from common import DATA, read_csv, read_wav, resolve_audio, sha256
from experiment import (baseline_thresholds, baseline_window, calibrate, features,
                        metrics, partition, prediction, raw_prediction)
from prepare import fingerprint


def load_model(path, split):
    model = json.loads(Path(path).read_text())
    if model.get("type") != "augmented_centroid_v1":
        raise ValueError("Expected augmented_centroid_v1 model")
    rows = partition(load_split(split))
    for part in ("train", "val"):
        subset = [r for r in rows if r["split"] == part]
        if (model.get(part + "_sha256") != sorted(r["sha256"] for r in subset) or
                model.get(part + "_source_groups") != sorted({r["source_group"] for r in subset}) or
                model.get(part + "_clusters") != sorted({r["cluster"] for r in subset})):
            raise ValueError("Model provenance does not match the current split")
    if set(model["centres"]) != {r["instrumento"] for r in rows if r["split"] == "train"}:
        raise ValueError("Model classes do not match training sources")
    return model, rows


def checked_manifest(manifest, reference, fingerprints, seen):
    rows = read_csv(manifest)
    if not rows:
        raise ValueError("Bank manifest is empty")
    for r in rows:
        if (not r.get("path") or not r.get("label") or not r.get("source_id") or
                r.get("verified") != "yes"):
            raise ValueError("Each row needs path,label,source_id,verified=yes")
    allowed = {"bongo", "conga", "timbale", "hand_drum", "hi_hat", "shaker", "bass",
               "agogo", "cabasa", "claves", "cowbell", "darbuka", "unknown"}
    if any(r["label"] not in allowed for r in rows):
        raise ValueError("Unrecognised canonical label in manifest")
    known_hashes = {r["sha256"] for r in reference}
    known_sources = {r["source_group"] for r in reference}
    if any(r["source_id"] in known_sources for r in rows):
        raise ValueError("A local source matches a VCSL source group")
    checked = []
    for r in rows:
        path = Path(r["path"])
        if not path.is_absolute():
            path = Path(manifest).resolve().parent / path
        path = path.resolve(strict=True)
        digest = sha256(path)
        if digest in known_hashes or digest in seen:
            raise ValueError(f"Exact duplicate of VCSL or another bank entry: {path}")
        seen.add(digest)
        sig = fingerprint(path)
        if sig and any(other and abs(sum(a*b for a, b in zip(sig, other))) >= .995
                       for other in fingerprints):
            raise ValueError(f"Possible near-duplicate of VCSL: {path}")
        checked.append((r, path, digest, sig))
    return checked


def bank(args, model, reference):
    fingerprints = [fingerprint(resolve_audio(r["ruta_relativa"])) for r in reference]
    seen = set()
    calibration_path = getattr(args, "calibration_manifest", None)
    validation = checked_manifest(calibration_path, reference, fingerprints, seen) if calibration_path else []
    rows = checked_manifest(args.manifest, reference, fingerprints, seen)
    if {r["source_id"] for r, _, _, _ in validation} & {r["source_id"] for r, _, _, _ in rows}:
        raise ValueError("A local source crosses validation and test partitions")
    if any(vsig and tsig and abs(sum(a*b for a, b in zip(vsig, tsig))) >= .995
           for _, _, _, vsig in validation for _, _, _, tsig in rows):
        raise ValueError("Possible near-duplicate crosses validation and test partitions")
    if validation:
        scored = []
        for r, path, _, _ in validation:
            rate, samples = read_wav(path)
            label, score = raw_prediction(model, features(rate, samples))
            scored.append((r["label"], label, score))
        calibrate(model, scored)
    thresholds = baseline_thresholds(args.baseline)
    truth, candidate, base, nearest_labels, records = [], [], [], [], []
    source_counts = collections.defaultdict(set)
    for r, path, digest, _ in rows:
        rate, samples = read_wav(path)
        label, nearest, score = prediction(model, features(rate, samples))
        baseline = baseline_window(args.baseline, thresholds, rate, samples)
        truth.append(r["label"])
        candidate.append(label)
        nearest_labels.append(nearest)
        base.append(baseline)
        source_counts[r["label"]].add(r["source_id"])
        records.append({"sha256": digest, "truth": r["label"], "source_id": r["source_id"],
                        "candidate": label, "uncalibrated_nearest": nearest,
                        "similarity_not_probability": score, "baseline": baseline})
    result = {"scope": "local one-shots; source independence and labels attested by manifest, not verified by script",
              "candidate_model_sha256": sha256(args.model), "baseline_sha256": sha256(args.baseline),
              "calibration_origin": "local validation" if validation else "VCSL validation",
              "calibration": model["calibration"],
              "calibration_sha256": sorted(digest for _, _, digest, _ in validation),
              "calibration_source_ids": sorted({r["source_id"] for r, _, _, _ in validation}),
              "source_counts": {k: len(v) for k, v in source_counts.items()},
              "candidate": metrics(truth, candidate), "baseline": metrics(truth, base),
              "uncalibrated_nearest_diagnostic": metrics(truth, nearest_labels),
              "predictions": records,
              "warning": "Partial near-duplicate fingerprints do not prove source independence; "
                         "verify labels and source provenance manually."}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("Bank samples:", len(rows), "results:", output)


def loop(args, model):
    result = subprocess.run([args.baseline, "--instrument-diagnostics", args.input, str(args.bpm)],
                            check=True, text=True, capture_output=True)
    lines = result.stdout.splitlines()
    if not lines:
        raise ValueError("Baseline returned no diagnostics header")
    rows = list(csv.DictReader(io.StringIO(result.stdout)))
    fields = lines[0].split(",") + ["candidate", "uncalibrated_nearest", "similarity_not_probability"]
    rate, samples = read_wav(args.input)
    for row in rows:
        row.update(candidate="", uncalibrated_nearest="", similarity_not_probability="")
        if row["stage"] == "raw":
            start = int(row["sample"])
            if not 0 <= start < len(samples):
                raise ValueError("Baseline event is outside input WAV")
            label, nearest, score = prediction(model, features(rate, samples[start:start + round(.128*rate)]))
            row.update(candidate=label, uncalibrated_nearest=nearest, similarity_not_probability=score)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    output.with_suffix(output.suffix + ".json").write_text(json.dumps({
        "input_sha256": sha256(args.input), "baseline_sha256": sha256(args.baseline),
        "candidate_sha256": sha256(args.model), "bpm": args.bpm,
        "diagnostics": result.stderr.strip(),
        "note": "Baseline raw-event windows only; unlabelled loop yields no accuracy or timing metrics."
    }, indent=2) + "\n")
    print("Loop diagnostics:", output)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("bank")
    b.add_argument("--manifest", required=True)
    b.add_argument("--calibration-manifest", help="Separate labelled local validation sources")
    l = sub.add_parser("loop")
    l.add_argument("--input", required=True)
    l.add_argument("--bpm", required=True, type=float)
    for parser in (b, l):
        parser.add_argument("--baseline", required=True)
        parser.add_argument("--model", default=str(DATA / "experiment_model.json"))
        parser.add_argument("--split", default=str(DATA / "splits.csv"))
        parser.add_argument("--output", required=True)
    args = p.parse_args()
    model, rows = load_model(args.model, args.split)
    if args.command == "bank":
        bank(args, model, rows)
    else:
        loop(args, model)


if __name__ == "__main__":
    main()
