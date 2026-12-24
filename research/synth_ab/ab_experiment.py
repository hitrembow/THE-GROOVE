"""Isolated A/B: real-only (A) vs real + controlled synthetic percussion in TRAIN only (B).

Research only. Production code, thresholds and labels are untouched. Reuses the repo's
augmented_centroid feature extractor (research/vcsl_cc0/experiment.py) so A, B and the
baseline are judged by the same real audio.
"""
import argparse
import collections
import csv
import io
import json
import math
import random
import re
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vcsl_cc0"))
sys.path.insert(0, str(HERE))
from common import read_csv, read_wav, resolve_audio, sha256, source_group  # noqa: E402
from experiment import (augment, baseline_thresholds, baseline_window, features,  # noqa: E402
                        metrics, raw_prediction)
from prepare import fingerprint  # noqa: E402

DATA = HERE / "data"
CORE = ("conga", "bongo", "shaker", "hi_hat", "cowbell", "claves")  # real classes the task targets
SYNTH_CLASSES = CORE  # timbale is synthesised but has no real class, so B never trains on it
HATS = ("hi_hat", "shaker")
ROUNDS = 3
PROPORTIONS = (.20, .25, .30)
MAIN_PROPORTION = .25
SEEDS = (1, 2, 3)
NEAR_DUPLICATE = .995


def device_key(relative):
    """Physical instrument inside a VCSL folder (drum, shaker or articulation set)."""
    folder, label = source_group(relative)
    name = Path(relative).name
    if label == "hi_hat":  # single kit: closed vs open/loose articulations are the only split available
        tag = "closed" if re.match(r"HiHat_(Close|HitC)", name) else "open_loose"
    elif label == "darbuka":
        tag = name.split("_")[1]
    elif label == "shaker" and folder.endswith("Legacy"):
        tag = "legacy"
    elif label == "agogo":
        tag = "legacy" if name.startswith("agogoBell") else "agogo"
    else:
        tag = name.split("_")[0]
    return f"{folder}::{tag}"


def load_vcsl(manifest=None):
    manifest = manifest or HERE.parent / "vcsl_cc0" / "manifest.csv"
    rows = []
    for r in read_csv(manifest):
        path = resolve_audio(r["ruta_relativa"])
        if sha256(path) != r["sha256"]:
            raise ValueError(f"VCSL file does not match manifest: {r['ruta_relativa']}")
        folder, label = source_group(r["ruta_relativa"])
        rows.append({"path": path, "relative": r["ruta_relativa"], "label": label, "sha256": r["sha256"],
                     "folder": folder, "device": device_key(r["ruta_relativa"])})
    if not rows:
        raise ValueError("Empty VCSL manifest")
    return rows


def assign(rows, round_index):
    """Leave-one-device-out per class. Devices never cross train/val/test.

    Classes with >=3 devices also hold out a different device for calibration (val);
    classes with 2 devices have train+test only; single-device classes are train only.
    """
    devices = collections.defaultdict(list)
    for r in rows:
        if r["device"] not in devices[r["label"]]:
            devices[r["label"]].append(r["device"])
    part = {}
    for devs in devices.values():
        devs.sort()
        part.update({d: "train" for d in devs})
        if len(devs) >= 2 and round_index < len(devs):
            part[devs[round_index]] = "test"
            if len(devs) >= 3:
                part[devs[(round_index + 1) % len(devs)]] = "val"
    return [dict(r, split=part[r["device"]]) for r in rows]


def drop_near_duplicates(rows, prints):
    """Remove train/val files nearly identical to any test file; return survivors and removed count."""
    test = [r for r in rows if r["split"] == "test"]
    keep, removed = [], 0
    for r in rows:
        if r["split"] != "test" and any(
                prints[r["sha256"]] and prints[t["sha256"]] and
                abs(sum(a * b for a, b in zip(prints[r["sha256"]], prints[t["sha256"]]))) >= NEAR_DUPLICATE
                for t in test):
            removed += 1
            continue
        keep.append(r)
    return keep, removed


def check_no_leak(rows):
    for key in ("device", "sha256"):
        owners = collections.defaultdict(set)
        for r in rows:
            owners[r[key]].add(r["split"])
        if any(len(v) > 1 for v in owners.values()):
            raise ValueError(f"{key} crosses partitions")
    if any(r.get("synthetic") for r in rows if r["split"] != "train"):
        raise ValueError("Synthetic audio outside train")


class Bank:
    """Feature cache: real train files get the repo's 5 train-only augmentations."""
    def __init__(self):
        self.augmented, self.plain, self.baseline = {}, {}, {}

    def train_vectors(self, row):
        key = str(row["path"])
        if key not in self.augmented:
            rate, samples = read_wav(row["path"])
            self.augmented[key] = [features(rate, a) for a in augment(rate, samples)]
        return self.augmented[key]

    def eval_vector(self, row):
        key = str(row["path"])
        if key not in self.plain:
            if key in self.augmented:
                self.plain[key] = self.augmented[key][0]
            else:
                rate, samples = read_wav(row["path"])
                self.plain[key] = features(rate, samples)
        return self.plain[key]


def synthetic_pool(directory=None):
    """Return {label: [(file, vector)]} from generate_synth_perc.py output."""
    directory = Path(directory or DATA / "train_oneshots")
    truth = read_csv(directory / "truth.csv")
    if not truth or any(r["role"] != "train_only" for r in truth):
        raise ValueError("Synthetic truth must be train_only")
    pool = collections.defaultdict(list)
    for r in truth:
        if r["instrument"] in SYNTH_CLASSES:
            rate, samples = read_wav(directory / r["file"])
            pool[r["instrument"]].append((r["file"], features(rate, samples)))
    return pool


def pick_synthetic(pool, classes, n_real_vectors, proportion, seed):
    """Balanced draw so synthetic vectors are `proportion` of the final training set."""
    labels = [c for c in SYNTH_CLASSES if c in classes]
    total = round(n_real_vectors * proportion / (1 - proportion))
    rng = random.Random(seed)
    chosen = []
    for i, label in enumerate(labels):
        count = total // len(labels) + (1 if i < total % len(labels) else 0)
        items = sorted(pool[label])
        if len(items) < count:
            raise ValueError("Synthetic pool too small for requested proportion")
        rng.shuffle(items)
        chosen += [(label, v) for _, v in items[:count]]
    return chosen


def fit(vectors, labels):
    """Same normalised-centroid learner as the repo's augmented_centroid_v1."""
    width = len(vectors[0])
    mean = [sum(v[i] for v in vectors) / len(vectors) for i in range(width)]
    scale = [max(1e-6, math.sqrt(sum((v[i] - mean[i]) ** 2 for v in vectors) / len(vectors)))
             for i in range(width)]
    by_label = collections.defaultdict(list)
    for label, v in zip(labels, vectors):
        by_label[label].append([(x - m) / s for x, m, s in zip(v, mean, scale)])
    if len(by_label) < 2:
        raise ValueError("At least two training classes required")
    return {"mean": mean, "scale": scale, "threshold": None,
            "centres": {l: [sum(v[i] for v in vs) / len(vs) for i in range(width)]
                        for l, vs in sorted(by_label.items())}}


def calibrate(model, scored):
    """One global similarity threshold on real validation: highest-coverage cut with precision >0.8.

    Per-class thresholds (repo default) would leave classes without a validation device
    permanently 'unknown'; one shared rule keeps A and B calibrated identically.
    """
    best = None
    for tau in sorted({s for _, _, s in scored}):
        accepted = [(t, g) for t, g, s in scored if s >= tau]
        correct = sum(t == g for t, g in accepted)
        if accepted and correct / len(accepted) > .8 and (best is None or correct > best[0]):
            best = (correct, tau)
    model["threshold"] = best[1] if best else None
    model["calibration"] = {"samples": len(scored), "threshold": model["threshold"]}


def predict(model, vector):
    name, score = raw_prediction(model, vector)
    ok = model["threshold"] is not None and score >= model["threshold"]
    return (name if ok else "unknown"), score


def train_pair(train_items, val_items, synth_items):
    """Return (A, B) trained on identical real data; B also receives synth_items. Same calibration set."""
    vectors = [v for _, v in train_items]
    labels = [l for l, _ in train_items]
    a = fit(vectors, labels)
    b = fit(vectors + [v for _, v in synth_items], labels + [l for l, _ in synth_items])
    for model in (a, b):
        calibrate(model, [(l, *raw_prediction(model, v)) for l, v in val_items])
    return a, b


def macro_f1(truth, pred, classes):
    f1s = []
    for c in classes:
        support = sum(t == c for t in truth)
        if support:
            tp = sum(t == c and p == c for t, p in zip(truth, pred))
            f1s.append(2 * tp / (support + sum(p == c for p in pred)))
    return sum(f1s) / len(f1s) if f1s else 0.


def summarize(truth, pred, classes=None):
    if classes is not None:
        idx = [i for i, t in enumerate(truth) if t in classes]
        truth, pred = [truth[i] for i in idx], [pred[i] for i in idx]
    m = metrics(truth, pred)
    others = [i for i, t in enumerate(truth) if t not in HATS]
    return {"n": len(truth), "accuracy": sum(t == p for t, p in zip(truth, pred)) / len(truth),
            "macro_f1": macro_f1(truth, pred, sorted(set(truth))),
            "abstention_rate": sum(p == "unknown" for p in pred) / len(pred),
            "hat_shaker_false_positive_rate": (sum(pred[i] in HATS for i in others) / len(others)
                                                if others else None),
            "hat_shaker_as_hand_drum_rate": m["hats_shakers"]["false_hand_rate"],
            "per_class": {k: v for k, v in m["per_class"].items() if v["support"] or v["predicted"]},
            "confusion_matrix": {a: {b: n for b, n in row.items() if n}
                                 for a, row in m["confusion_matrix"].items() if any(row.values())}}


def grouped_bootstrap(truth, pred_a, pred_b, groups, classes, reps=2000, seed=7):
    """Resample whole devices; returns the 95% CI of macro-F1(B) - macro-F1(A)."""
    by_group = collections.defaultdict(list)
    for i, g in enumerate(groups):
        if truth[i] in classes:
            by_group[g].append(i)
    keys = sorted(by_group)
    rng = random.Random(seed)
    diffs = []
    for _ in range(reps):
        idx = [i for g in (rng.choice(keys) for _ in keys) for i in by_group[g]]
        t = [truth[i] for i in idx]
        diffs.append(macro_f1(t, [pred_b[i] for i in idx], classes) -
                     macro_f1(t, [pred_a[i] for i in idx], classes))
    diffs.sort()
    return {"groups": len(keys), "reps": reps, "ci95": [diffs[int(.025 * reps)], diffs[int(.975 * reps) - 1]],
            "mean_difference": sum(diffs) / reps}


def run_folds(baseline, bank, pool, rows, seeds=SEEDS, proportions=PROPORTIONS):
    prints = {r["sha256"]: fingerprint(r["path"]) for r in rows}
    thresholds = baseline_thresholds(baseline) if baseline else None
    records, folds = [], []
    for round_index in range(ROUNDS):
        fold, removed = drop_near_duplicates(assign(rows, round_index), prints)
        check_no_leak(fold)
        part = {p: [r for r in fold if r["split"] == p] for p in ("train", "val", "test")}
        if not part["test"] or not part["val"]:
            raise ValueError("Fold lacks test or validation devices")
        train_items = [(r["label"], v) for r in part["train"] for v in bank.train_vectors(r)]
        val_items = [(r["label"], bank.eval_vector(r)) for r in part["val"]]
        classes = {l for l, _ in train_items}
        configs, synth_counts = {}, {}
        for p in proportions:
            for seed in seeds:
                synth = pick_synthetic(pool, classes, len(train_items), p, seed)
                key = f"p{int(p * 100)}_s{seed}"
                configs[key] = train_pair(train_items, val_items, synth)
                synth_counts[key] = len(synth)
        a = next(iter(configs.values()))[0]  # A never depends on synthetic data
        folds.append({"round": round_index, "near_duplicates_removed": removed,
                      "partition_files": {k: len(v) for k, v in part.items()},
                      "test_devices": sorted({r["device"] for r in part["test"]}),
                      "val_devices": sorted({r["device"] for r in part["val"]}),
                      "train_devices": sorted({r["device"] for r in part["train"]}),
                      "threshold_A": a["threshold"],
                      "threshold_B": {k: m[1]["threshold"] for k, m in configs.items()},
                      "synthetic_vectors": synth_counts, "real_train_vectors": len(train_items)})
        for r in part["test"]:
            vector = bank.eval_vector(r)
            rec = {"sha256": r["sha256"], "device": r["device"], "round": round_index, "truth": r["label"],
                   "A": predict(a, vector)[0], "A_nearest": raw_prediction(a, vector)[0],
                   "B": {k: predict(m[1], vector)[0] for k, m in configs.items()},
                   "B_nearest": {k: raw_prediction(m[1], vector)[0] for k, m in configs.items()}}
            if thresholds:
                if r["sha256"] not in bank.baseline:
                    rate, samples = read_wav(r["path"])
                    bank.baseline[r["sha256"]] = baseline_window(baseline, thresholds, rate, samples)
                rec["baseline"] = bank.baseline[r["sha256"]]
            records.append(rec)
    return records, folds


def evaluate(records, proportions=PROPORTIONS, seeds=SEEDS):
    truth = [r["truth"] for r in records]
    groups = [(r["round"], r["device"]) for r in records]
    result = {"configs": {}}
    views = {"all_classes": None, "core_classes": set(CORE)}
    if "baseline" in records[0]:
        result["baseline"] = {v: summarize(truth, [r["baseline"] for r in records], c) for v, c in views.items()}
    result["A_real_only"] = {v: summarize(truth, [r["A"] for r in records], c) for v, c in views.items()}
    result["A_real_only_uncalibrated_nearest"] = {
        v: summarize(truth, [r["A_nearest"] for r in records], c) for v, c in views.items()}
    main_runs = []
    for p in proportions:
        per_seed = {}
        for seed in seeds:
            key = f"p{int(p * 100)}_s{seed}"
            pred = [r["B"][key] for r in records]
            nearest = [r["B_nearest"][key] for r in records]
            per_seed[key] = {"summary": {v: summarize(truth, pred, c) for v, c in views.items()},
                             "uncalibrated_nearest_summary": {
                                 v: summarize(truth, nearest, c) for v, c in views.items()},
                             "bootstrap_core_macro_f1_B_minus_A": grouped_bootstrap(
                                 truth, [r["A"] for r in records], pred, groups, set(CORE)),
                             "bootstrap_uncalibrated_core_macro_f1_B_minus_A": grouped_bootstrap(
                                 truth, [r["A_nearest"] for r in records], nearest, groups, set(CORE))}
        result["configs"][f"B_p{int(p * 100)}"] = per_seed
        if abs(p - MAIN_PROPORTION) < 1e-9:
            main_runs = list(per_seed.values())
    result["verdict"] = verdict(result["A_real_only"], result["A_real_only_uncalibrated_nearest"], main_runs)
    return result


def verdict(a, a_nearest, runs):
    """B is recommended only if every seed beats A on real core classes without worse hats/shakers.

    Both the calibrated (with Unknown) and the calibration-free nearest-centroid views must agree.
    """
    ca = a["core_classes"]
    checks = []
    for run in runs:
        cb = run["summary"]["core_classes"]
        ci = run["bootstrap_core_macro_f1_B_minus_A"]["ci95"]
        checks.append({
            "macro_f1_improves_with_ci_above_zero": ci[0] > 0,
            "uncalibrated_macro_f1_improves_with_ci_above_zero":
                run["bootstrap_uncalibrated_core_macro_f1_B_minus_A"]["ci95"][0] > 0,
            "uncalibrated_hat_shaker_false_positives_not_worse":
                (run["uncalibrated_nearest_summary"]["core_classes"]["hat_shaker_false_positive_rate"] or 0) <=
                (a_nearest["core_classes"]["hat_shaker_false_positive_rate"] or 0),
            "macro_f1_at_least_0.80": cb["macro_f1"] >= .8,
            "hat_shaker_false_positives_not_worse": (cb["hat_shaker_false_positive_rate"] or 0) <=
                                                    (ca["hat_shaker_false_positive_rate"] or 0),
            "abstention_not_higher_by_5pp": cb["abstention_rate"] <= ca["abstention_rate"] + .05})
    ok = bool(checks) and all(all(c.values()) for c in checks)
    return {"recommend_B": ok, "decision": "B recommendable (still needs independent local validation)"
            if ok else "B discarded: does not meet every real-audio criterion", "per_seed_checks": checks,
            "core_macro_f1_A": ca["macro_f1"], "core_macro_f1_A_uncalibrated": a_nearest["core_classes"]["macro_f1"],
            "core_macro_f1_B_uncalibrated_mean": statistics.mean(
                r["uncalibrated_nearest_summary"]["core_classes"]["macro_f1"] for r in runs) if runs else None,
            "core_macro_f1_B_mean": statistics.mean(r["summary"]["core_classes"]["macro_f1"] for r in runs)
            if runs else None}


# ---------------------------------------------------------------- timing / overlaps (synthetic only)
def diagnostics(baseline, wav, bpm):
    out = subprocess.run([baseline, "--instrument-diagnostics", str(wav), str(bpm)], check=True,
                         capture_output=True, text=True).stdout
    return list(csv.DictReader(io.StringIO(out)))


def match(truth, predicted, rate, tolerance_ms):
    """Closest-first one-to-one pairing; returns ([(truth_index, signed_error_ms, predicted_index)], unmatched predictions)."""
    window = rate * tolerance_ms / 1000.
    pairs = sorted((abs(t["onset_sample"] - p), i, j) for i, t in enumerate(truth)
                   for j, p in enumerate(predicted) if abs(t["onset_sample"] - p) <= window)
    used_t, used_p, matched = set(), set(), []
    for _, i, j in pairs:
        if i not in used_t and j not in used_p:
            used_t.add(i)
            used_p.add(j)
            matched.append((i, (predicted[j] - truth[i]["onset_sample"]) * 1000. / rate, j))
    return matched, len(predicted) - len(used_p)


def timing_eval(baseline, directory=None, tolerance_ms=25.):
    directory = Path(directory or DATA / "eval_timing")
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("never_for_classification") is not True:
        raise ValueError("Unexpected eval_timing manifest")
    stages = {"raw": [], "isolated": []}
    roles = collections.defaultdict(lambda: {"truth": 0, "matched": {"raw": 0, "isolated": 0}})
    spurious = {"raw": 0, "isolated": 0}
    detections = {"raw": 0, "isolated": 0}
    total = 0
    for loop in manifest["loops"]:
        truth = [dict(r, onset_sample=int(r["onset_sample"]))
                 for r in read_csv(directory / f"{loop['name']}.truth.csv")]
        rate, _ = read_wav(directory / f"{loop['name']}.wav")
        rows = diagnostics(baseline, directory / f"{loop['name']}.wav", loop["bpm"])
        total += len(truth)
        for r in truth:
            roles[r["role"]]["truth"] += 1
        for stage in stages:
            pred = [int(r["sample"]) for r in rows if r["stage"] == stage]
            matched, extra = match(truth, pred, rate, tolerance_ms)
            detections[stage] += len(pred)
            spurious[stage] += extra
            for i, error, _ in matched:
                stages[stage].append((truth[i]["role"], error))
                roles[truth[i]["role"]]["matched"][stage] += 1
    result = {"scope": "synthetic multilayer loops; timing and overlap/ghost detection only, "
                       "never classification scoring",
              "tolerance_ms": tolerance_ms, "truth_events": total,
              "note": "A and B classify one-shot windows; they do not alter onset times, so timing "
                      "is a property of the unchanged baseline detector."}
    for stage, items in stages.items():
        errors = sorted(abs(e) for _, e in items)
        main = sorted(abs(e) for role, e in items if role == "main")
        result[stage] = {
            "detections": detections[stage], "matched": len(items), "recall": len(items) / total,
            "unmatched_detections": spurious[stage],
            "median_abs_error_ms": statistics.median(errors) if errors else None,
            "median_signed_error_ms": statistics.median(e for _, e in items) if items else None,
            "p90_abs_error_ms": errors[int(.9 * (len(errors) - 1))] if errors else None,
            "median_abs_error_main_ms": statistics.median(main) if main else None,
            "share_under_3ms": sum(e < 3 for e in errors) / len(errors) if errors else None,
            "meets_median_under_3ms": bool(errors) and statistics.median(errors) < 3.,
            "recall_by_role": {role: v["matched"][stage] / v["truth"] for role, v in sorted(roles.items())}}
    result["truth_by_role"] = {role: v["truth"] for role, v in sorted(roles.items())}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", required=True, help="Path to a built groove_cli (never rebuilt here)")
    p.add_argument("--synth-dir", default=str(DATA / "train_oneshots"))
    p.add_argument("--timing-dir", default=str(DATA / "eval_timing"))
    p.add_argument("--output", default=str(HERE / "ab_metrics.json"))
    args = p.parse_args()
    rows = load_vcsl()
    bank = Bank()
    records, folds = run_folds(args.baseline, bank, synthetic_pool(args.synth_dir), rows)
    result = evaluate(records)
    main_key = f"p{int(MAIN_PROPORTION * 100)}_s{SEEDS[0]}"
    result.update({
        "protocol": {
            "real_data": "VCSL CC0 (research/vcsl_cc0), grouped by physical device inside each class folder",
            "limitation": "Devices come from the same VCSL sessions; this is NOT session-independent. "
                          "The strict folder-disjoint split has no class present in both train and test, "
                          "so it cannot score classification. Independent local audio is still required.",
            "rounds": ROUNDS, "proportions_synthetic_share_of_train": list(PROPORTIONS),
            "main_proportion": MAIN_PROPORTION, "seeds": list(SEEDS),
            "classes_synthesised_for_B": list(SYNTH_CLASSES),
            "excluded_from_B": ["timbale (no real class; would create a new label)"],
            "same_for_A_and_B": "features, augmentation of real data, learner, calibration rule and val set",
            "calibration": "one global similarity threshold on real validation (precision>0.8, max coverage)"},
        "folds": folds, "test_samples": len(records), "baseline_sha256": sha256(args.baseline),
        "timing": timing_eval(args.baseline, args.timing_dir),
        "predictions_note": f"B column is {main_key}",
        "predictions": [dict({k: v for k, v in r.items() if k not in ("B", "B_nearest")}, B=r["B"][main_key],
                                  B_nearest=r["B_nearest"][main_key]) for r in records]})
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("A core macro-F1:", round(result["A_real_only"]["core_classes"]["macro_f1"], 3),
          "| verdict:", result["verdict"]["decision"], "| written:", args.output)


if __name__ == "__main__":
    main()
