"""Local A/B on the user's real bank and a real loop, without copying or uploading any audio.

Run on the Mac (needs `python3`, a built `groove_cli`, and VCSL fetched once via
`python3 research/vcsl_cc0/prepare.py fetch`; synthetic one-shots via
`python3 research/synth_ab/generate_synth_perc.py`). Outputs go to research/synth_ab/data/ (git-ignored).

  bank   A vs B vs baseline on a labelled local bank (CSV: path,label,source_id,verified=yes)
  loop   A/B predictions on baseline raw events of a real loop (e.g. RARE_Bongo_pattern_104_WET_loop.wav)
  timing baseline onset error / ghost / overlap recall on the synthetic eval_timing loops
"""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ab_experiment import (DATA, MAIN_PROPORTION, SEEDS, Bank, assign, check_no_leak,  # noqa: E402
                           diagnostics, evaluate, load_vcsl, match, pick_synthetic, predict,
                           synthetic_pool, timing_eval, train_pair)
from eval_local_bank import checked_manifest  # noqa: E402
from experiment import baseline_thresholds, baseline_window, features, raw_prediction  # noqa: E402
from common import read_csv, read_wav, sha256  # noqa: E402
from prepare import fingerprint  # noqa: E402


def local_rows(checked, role):
    return [{"path": path, "label": r["label"], "sha256": digest, "device": f"local:{r['source_id']}",
             "split": role} for r, path, digest, _ in checked]


def verified(args, vcsl):
    """Validate every local manifest against VCSL and each other (hashes, sources, near-duplicates)."""
    reference = [{"sha256": r["sha256"], "source_group": r["folder"]} for r in vcsl]
    prints = [fingerprint(r["path"]) for r in vcsl]
    seen, parts = set(), {}
    for role, manifest in (("train", args.train_manifest), ("val", args.calibration_manifest),
                           ("test", getattr(args, "manifest", None))):
        if manifest:
            parts[role] = checked_manifest(manifest, reference, prints, seen)
    sources = {role: {r["source_id"] for r, _, _, _ in items} for role, items in parts.items()}
    roles = list(sources)
    for i, a in enumerate(roles):
        for b in roles[i + 1:]:
            if sources[a] & sources[b]:
                raise ValueError(f"A local source crosses {a} and {b}")
    for role in ("train", "val"):
        if role in parts and "test" in parts and any(
                t and o and abs(sum(x * y for x, y in zip(t, o))) >= .995
                for _, _, _, t in parts["test"] for _, _, _, o in parts[role]):
            raise ValueError(f"Possible near-duplicate between {role} and test")
    return parts


def training_sets(vcsl, parts, bank):
    """Real train = VCSL (+ local train manifest); calibration = local val manifest, else held-out VCSL devices."""
    if "val" in parts:
        rows = [dict(r, split="train") for r in vcsl]
        val = local_rows(parts["val"], "val")
    else:
        rows = [dict(r, split="train" if r["split"] == "test" else r["split"]) for r in assign(vcsl, 0)]
        val = [r for r in rows if r["split"] == "val"]
    train = [r for r in rows if r["split"] == "train"] + local_rows(parts.get("train", []), "train")
    check_no_leak(train + val)
    train_items = [(r["label"], v) for r in train for v in bank.train_vectors(r)]
    val_items = [(r["label"], bank.eval_vector(r)) for r in val]
    if not val_items:
        raise ValueError("No calibration data available")
    return train_items, val_items


def build_models(args, train_items, val_items):
    """A (real only) and every B variant share training data and calibration set."""
    pool = synthetic_pool(args.synth_dir)
    classes = {label for label, _ in train_items}
    models = {}
    for p in args.proportions:
        for seed in args.seeds:
            a, b = train_pair(train_items, val_items, pick_synthetic(pool, classes, len(train_items), p, seed))
            models["A"] = a
            models[f"p{int(p * 100)}_s{seed}"] = b
    return models


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def bank_command(args, vcsl):
    bank = Bank()
    parts = verified(args, vcsl)
    if "test" not in parts:
        raise ValueError("--manifest is required")
    models = build_models(args, *training_sets(vcsl, parts, bank))
    thresholds = baseline_thresholds(args.baseline)
    variants = [k for k in models if k != "A"]
    records = []
    for row in local_rows(parts["test"], "test"):
        vector = bank.eval_vector(row)
        rate, samples = read_wav(row["path"])
        records.append({
            "sha256": row["sha256"], "device": row["device"], "round": 0, "truth": row["label"],
            "baseline": baseline_window(args.baseline, thresholds, rate, samples),
            "A": predict(models["A"], vector)[0], "A_nearest": raw_prediction(models["A"], vector)[0],
            "B": {k: predict(models[k], vector)[0] for k in variants},
            "B_nearest": {k: raw_prediction(models[k], vector)[0] for k in variants}})
    result = evaluate(records, args.proportions, args.seeds)
    first = variants[0]
    result.update({"scope": "local bank; labels and source independence attested by manifests, not verified",
                   "test_samples": len(records), "sources": sorted({r["device"] for r in records}),
                   "calibration_origin": "local calibration manifest" if "val" in parts else "held-out VCSL devices",
                   "local_training_rows": len(parts.get("train", [])), "baseline_sha256": sha256(args.baseline),
                   "thresholds": {k: m["threshold"] for k, m in models.items()},
                   "predictions_note": f"B column is {first}",
                   "predictions": [dict({k: v for k, v in r.items() if k not in ("B", "B_nearest")},
                                        B=r["B"][first], B_nearest=r["B_nearest"][first]) for r in records]})
    write(args.output, result)
    print("Verdict:", result["verdict"]["decision"])


def loop_command(args, vcsl):
    bank = Bank()
    parts = verified(args, vcsl) if (args.train_manifest or args.calibration_manifest) else {}
    models = build_models(args, *training_sets(vcsl, parts, bank))
    rate, samples = read_wav(args.input)
    rows = [r for r in diagnostics(args.baseline, args.input, args.bpm) if r["stage"] == "raw"]
    events, tally = [], {k: {} for k in models}
    for r in rows:
        start = int(r["sample"])
        vector = features(rate, samples[start:start + round(.128 * rate)])
        event = {"sample": start, "time_ms": r["time_ms"], "baseline": r["instrument"]}
        for key, model in models.items():
            event[key] = predict(model, vector)[0]
            tally[key][event[key]] = tally[key].get(event[key], 0) + 1
        events.append(event)
    summary = {"input_sha256": sha256(args.input), "raw_events": len(events), "label_counts": tally,
               "abstention_rate": {k: tally[k].get("unknown", 0) / len(events) if events else None for k in tally},
               "note": "Unannotated loop: no accuracy claim unless --annotations is supplied."}
    if args.annotations:
        truth = [{"onset_sample": int(a["onset_sample"]), "label": a["label"]} for a in read_csv(args.annotations)]
        matched, extra = match(truth, [e["sample"] for e in events], rate, 25.)
        errors = [abs(e) for _, e, _ in matched]
        summary["annotated"] = {
            "truth_events": len(truth), "matched": len(matched), "unmatched_detections": extra,
            "median_abs_error_ms": statistics.median(errors) if errors else None,
            "label_accuracy_on_matched": {
                k: sum(events[j][k] == truth[i]["label"] for i, _, j in matched) / len(matched) if matched else None
                for k in models}}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(events[0]) if events else ["sample"], lineterminator="\n")
        w.writeheader()
        w.writerows(events)
    write(path.with_suffix(".json"), summary)
    print("Loop raw events:", len(events), "->", path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("bank", "loop", "timing"):
        s = sub.add_parser(name)
        s.add_argument("--baseline", required=True, help="Path to groove_cli")
        s.add_argument("--output", required=True)
        if name == "timing":
            s.add_argument("--timing-dir", default=str(DATA / "eval_timing"))
            continue
        s.add_argument("--synth-dir", default=str(DATA / "train_oneshots"))
        s.add_argument("--train-manifest", help="Optional local support CSV used for TRAIN only")
        s.add_argument("--calibration-manifest", help="Optional local validation CSV (distinct sources)")
        s.add_argument("--proportions", type=float, nargs="+", default=[MAIN_PROPORTION])
        s.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
        if name == "bank":
            s.add_argument("--manifest", required=True, help="Test CSV: path,label,source_id,verified=yes")
        else:
            s.add_argument("--input", required=True, help="Real loop WAV, e.g. RARE_Bongo_pattern_104_WET_loop.wav")
            s.add_argument("--bpm", type=float, required=True)
            s.add_argument("--annotations", help="Optional CSV onset_sample,label for verified events")
    args = p.parse_args()
    if args.command == "timing":
        write(args.output, timing_eval(args.baseline, args.timing_dir))
        print("Timing written:", args.output)
    elif args.command == "bank":
        args.proportions = sorted(set(args.proportions) | {MAIN_PROPORTION})
        bank_command(args, load_vcsl())
    else:
        loop_command(args, load_vcsl())


if __name__ == "__main__":
    main()
