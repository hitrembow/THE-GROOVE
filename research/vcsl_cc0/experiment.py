"""Source-held-out, train-only augmentation experiment; never modifies production."""
import argparse
import collections
import json
import math
import struct
import subprocess
from pathlib import Path

from classify import LABELS, load_split
from common import DATA, ROOT, read_wav, resolve_audio, resample, sha256, write_csv

RATE = 16000
HAND = {"bongo", "conga", "timbale", "hand_drum"}
VAL_GROUPS = {"Idiophones/Struck Idiophones/Agogo Bells",
              "Idiophones/Struck Idiophones/Shaker - Legacy"}
TEST_GROUPS = {"Membranophones/Struck Membranophones/Darbuka",
               "Idiophones/Struck Idiophones/Shaker, Large"}
TARGETS = ("bongo", "conga", "timbale", "hand_drum", "hi_hat", "shaker", "bass")


def partition(rows):
    result = []
    clusters = collections.defaultdict(set)
    for row in rows:
        group = row["source_group"]
        part = "val" if group in VAL_GROUPS else "test" if group in TEST_GROUPS else "train"
        result.append(dict(row, split=part))
        for key in ("cluster", "source_group", "sha256"):
            clusters[(key, row[key])].add(part)
    if any(len(parts) != 1 for parts in clusters.values()):
        raise ValueError("A source or duplicate cluster crosses experiment partitions")
    if not VAL_GROUPS | TEST_GROUPS <= {r["source_group"] for r in rows}:
        raise ValueError("Required source groups are missing")
    return result


def window(rate, samples):
    if not samples or not all(math.isfinite(x) for x in samples):
        raise ValueError("Empty or non-finite audio")
    peak = max(map(abs, samples))
    if peak < 1e-8:
        raise ValueError("Silent audio")
    start = next(i for i, x in enumerate(samples) if abs(x) >= .1 * peak)
    return samples[start:start + max(8, round(rate * .128))]


def lowpass(samples, rate, cutoff):
    alpha = 1 - math.exp(-2 * math.pi * cutoff / rate)
    state = 0.
    output = []
    for value in samples:
        state += alpha * (value - state)
        output.append(state)
    return output


def augment(rate, samples):
    """Only call with training audio. Each augmentation remains a one-shot."""
    yield samples
    yield [x * .65 for x in samples]
    pitch = 2 ** (.4 / 12)
    yield resample(samples, round(rate * pitch), rate)
    lp = lowpass(samples, rate, 2800)
    yield [x * .75 + y * .25 for x, y in zip(samples, lp)]
    delay = max(1, round(.019 * rate))
    yield [x * .8 + (samples[i-delay] * .18 if i >= delay else 0.)
           for i, x in enumerate(samples)]


def features(rate, samples):
    if rate < 8000:
        raise ValueError("Sample rate must be at least 8 kHz")
    x = window(rate, samples)
    if rate > RATE:
        x = lowpass(x, rate, 6000)
    x = resample(x, rate, RATE)
    x = (x + [0.] * 2048)[:2048]
    energy = sum(a*a for a in x) + 1e-15
    values = []
    for hz in (80, 120, 180, 250, 350, 500, 700, 1000, 1400, 2000, 2800, 4000, 5500, 7000):
        coeff = 2 * math.cos(2 * math.pi * hz / RATE)
        q1 = q2 = 0.
        for sample in x:
            q0 = sample + coeff*q1 - q2
            q2, q1 = q1, q0
        values.append(math.log1p(max(0., q1*q1 + q2*q2 - coeff*q1*q2) / energy))
    for start in (0, 256, 512, 1024, 1536):
        values.append(math.log(1e-9 + sum(v*v for v in x[start:start+256]) / energy))
    return values


def raw_prediction(model, vector):
    z = [(x-m)/s for x, m, s in zip(vector, model["mean"], model["scale"])]
    distances = {name: sum((a-b)**2 for a, b in zip(z, centre))/len(z)
                 for name, centre in model["centres"].items()}
    name = min(distances, key=lambda x: (distances[x], x))
    return name, 1. / (1. + distances[name])


def prediction(model, vector):
    name, score = raw_prediction(model, vector)
    threshold = model["thresholds"].get(name)
    return (name if threshold is not None and score >= threshold else "unknown"), name, score


def calibrate(model, scored):
    if not scored:
        raise ValueError("Empty calibration partition")
    for label in model["centres"]:
        positives = sum(truth == label for truth, _, _ in scored)
        negatives = len(scored) - positives
        candidates = []
        if positives and negatives:
            for threshold in sorted({s for _, guess, s in scored if guess == label}):
                tp = sum(t == label and g == label and s >= threshold for t, g, s in scored)
                fp = sum(t != label and g == label and s >= threshold for t, g, s in scored)
                if tp and tp / (tp + fp) > .8:
                    candidates.append((2*tp / (positives + tp + fp), threshold))
        threshold = max(candidates)[1] if candidates else None
        model["thresholds"][label] = threshold
        model["calibration"][label] = {"positive": positives, "negative": negatives,
                                        "threshold": threshold}


def fit(rows):
    train = [r for r in rows if r["split"] == "train"]
    if not train:
        raise ValueError("Empty train partition")
    vectors, labels = [], []
    for row in train:
        rate, samples = read_wav(resolve_audio(row["ruta_relativa"]))
        for augmented in augment(rate, samples):
            vectors.append(features(rate, augmented))
            labels.append(row["instrumento"])
    width = len(vectors[0])
    mean = [sum(v[i] for v in vectors)/len(vectors) for i in range(width)]
    scale = [max(1e-6, math.sqrt(sum((v[i]-mean[i])**2 for v in vectors)/len(vectors)))
             for i in range(width)]
    by_label = collections.defaultdict(list)
    for label, v in zip(labels, vectors):
        by_label[label].append([(x-m)/s for x, m, s in zip(v, mean, scale)])
    if len(by_label) < 2:
        raise ValueError("At least two training classes required")
    model = {"type": "augmented_centroid_v1",
             "feature_config": "128ms, lowpass-6000, 16kHz, 14 Goertzel bands plus envelope",
             "augmentation": ["original", "gain_0.65", "pitch_+0.4_semitones", "lowpass_mix", "echo_19ms"],
             "mean": mean, "scale": scale,
             "centres": {label: [sum(v[i] for v in vectors_)/len(vectors_) for i in range(width)]
                         for label, vectors_ in sorted(by_label.items())},
             "train_sha256": sorted(r["sha256"] for r in train),
             "train_source_groups": sorted({r["source_group"] for r in train}),
             "train_clusters": sorted({r["cluster"] for r in train}),
             "thresholds": {}, "calibration": {}}
    val = [r for r in rows if r["split"] == "val"]
    scored = []
    for row in val:
        rate, samples = read_wav(resolve_audio(row["ruta_relativa"]))
        label, score = raw_prediction(model, features(rate, samples))
        scored.append((row["instrumento"], label, score))
    calibrate(model, scored)
    model["val_sha256"] = sorted(r["sha256"] for r in val)
    model["val_source_groups"] = sorted({r["source_group"] for r in val})
    model["val_clusters"] = sorted({r["cluster"] for r in val})
    return model


def baseline_thresholds(executable):
    result = subprocess.run([executable, "--thresholds"], check=True, capture_output=True, text=True)
    thresholds = [float(x) for x in result.stdout.split()]
    if len(thresholds) != 15 or not all(math.isfinite(x) for x in thresholds):
        raise ValueError("Unexpected baseline thresholds")
    return thresholds


def baseline_window(executable, thresholds, rate, samples):
    samples = window(rate, samples)
    if rate > 44100:
        samples = lowpass(samples, rate, 16000)
    samples = resample(samples, rate, 44100)
    if len(samples) < 8:
        raise ValueError("Window too short for baseline")
    signal = struct.pack("<" + "f"*len(samples), *samples)
    result = subprocess.run([executable, "--presence"],
                            input=struct.pack("<I", len(samples)) + signal + signal,
                            check=True, capture_output=True)
    if len(result.stdout) != 60:
        raise ValueError("Unexpected baseline output")
    scores = struct.unpack("<15f", result.stdout)
    if not all(math.isfinite(x) for x in scores):
        raise ValueError("Non-finite baseline scores")
    i = max(range(15), key=lambda k: scores[k])
    label = LABELS[i] if scores[i] >= thresholds[i] else "unknown"
    return "hi_hat" if label in ("open_hat", "closed_hat") else label


def metrics(truth, predicted):
    if not truth or len(truth) != len(predicted):
        raise ValueError("Metrics require paired nonempty labels")
    labels = sorted(set(TARGETS) | set(truth) | set(predicted))
    matrix = {actual: {guess: 0 for guess in labels} for actual in labels}
    for actual, guess in zip(truth, predicted):
        matrix[actual][guess] += 1
    stats = {}
    for label in labels:
        tp = matrix[label][label]
        support = sum(matrix[label].values())
        guessed = sum(matrix[x][label] for x in labels)
        p = tp / guessed if guessed else None
        r = tp / support if support else None
        f1 = (2 * tp / (support + guessed)) if support else None
        stats[label] = {"support": support, "predicted": guessed, "precision": p, "recall": r, "f1": f1}
    hats = [i for i, label in enumerate(truth) if label in ("hi_hat", "shaker")]
    bass = [i for i, label in enumerate(truth) if label == "bass"]
    return {"per_class": stats, "confusion_matrix": matrix,
            "hats_shakers": {"count": len(hats), "false_hand": sum(predicted[i] in HAND for i in hats),
                              "false_hand_rate": (sum(predicted[i] in HAND for i in hats)/len(hats)
                                                  if hats else None)},
            "bass": {"count": len(bass), "as_conga": sum(predicted[i] == "conga" for i in bass),
                     "as_unknown": sum(predicted[i] == "unknown" for i in bass)}}


def threshold_observations(stats):
    results = {}
    for label in TARGETS:
        entry = stats["per_class"][label]
        if not entry["support"]:
            results[label] = "not_evaluable_no_test_positives"
        elif entry["recall"] <= .8 or entry["f1"] <= .8 or (
                entry["precision"] is not None and entry["precision"] <= .8):
            results[label] = "below_target"
        elif entry["precision"] is None:
            results[label] = "not_evaluable_no_predictions"
        else:
            results[label] = "above_target_descriptive_not_independently_validated"
    return results


def run(split, baseline, model_path, output):
    rows = partition(load_split(split))
    model = fit(rows)
    test = [r for r in rows if r["split"] == "test"]
    if not test:
        raise ValueError("Empty test partition")
    used = set(model["train_sha256"]) | set(model["val_sha256"])
    used_groups = set(model["train_source_groups"]) | set(model["val_source_groups"])
    used_clusters = set(model["train_clusters"]) | set(model["val_clusters"])
    if any(r["sha256"] in used or r["source_group"] in used_groups or r["cluster"] in used_clusters for r in test):
        raise ValueError("Test leakage")
    thresholds = baseline_thresholds(baseline)
    truth, candidate, base, nearest_labels, raw = [], [], [], [], []
    for r in test:
        rate, samples = read_wav(resolve_audio(r["ruta_relativa"]))
        label, nearest, score = prediction(model, features(rate, samples))
        truth.append(r["instrumento"])
        candidate.append(label)
        nearest_labels.append(nearest)
        base.append(baseline_window(baseline, thresholds, rate, samples))
        raw.append({"sha256": r["sha256"], "truth": r["instrumento"], "candidate": label,
                    "uncalibrated_nearest": nearest, "similarity_not_probability": score, "baseline": base[-1]})
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(json.dumps(model, sort_keys=True, indent=2) + "\n")
    counts = collections.Counter((r["instrumento"], r["split"]) for r in rows)
    sources = collections.defaultdict(lambda: collections.defaultdict(set))
    for r in rows:
        sources[r["instrumento"]][r["split"]].add(r["source_group"])
    candidate_metrics = metrics(truth, candidate)
    baseline_metrics = metrics(truth, base)
    result = {"scope": "VCSL one-shots; grouped by folder, recording independence unverified",
              "source_support": {label: {part: {"wav": counts[label, part],
                                                 "groups": len(sources[label][part])}
                                         for part in ("train", "val", "test")}
                                 for label in sorted({r["instrumento"] for r in rows})},
              "test_count": len(test), "test_groups": sorted({r["source_group"] for r in test}),
              "model_sha256": sha256(model_path), "baseline_sha256": sha256(baseline),
              "calibration": model["calibration"], "baseline": baseline_metrics,
              "candidate": candidate_metrics,
              "uncalibrated_nearest_diagnostic": metrics(truth, nearest_labels),
              "predictions": raw,
              "test_threshold_observations": {"baseline": threshold_observations(baseline_metrics),
                                              "candidate": threshold_observations(candidate_metrics)},
              "timing": {"status": "not evaluated", "reason": "No human-verified source onset annotations"},
              "eligibility": {label: "not verified: independent train/validation/test sources unavailable"
                              for label in TARGETS}}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    write_csv(DATA / "experiment_split.csv", ["ruta_relativa", "instrumento", "source_group", "cluster", "split", "sha256"], rows)
    print("Test samples:", len(test), "results:", output)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default=str(DATA / "splits.csv"))
    p.add_argument("--baseline", required=True)
    p.add_argument("--model", default=str(DATA / "experiment_model.json"))
    p.add_argument("--output", default=str(ROOT / "candidate_metrics.json"))
    args = p.parse_args()
    run(args.split, args.baseline, args.model, args.output)


if __name__ == "__main__":
    main()
