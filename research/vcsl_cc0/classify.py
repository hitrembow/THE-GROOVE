"""Train a small real-recording-only candidate and evaluate against the native baseline."""
import argparse
import collections
import hashlib
import json
import math
import struct
import subprocess
from pathlib import Path

from common import DATA, ROOT, REPO, REVISION, read_csv, read_wav, resolve_audio, resample, sha256, source_group

LABELS = ["open_hat", "closed_hat", "hi_hat", "shaker", "clap", "snare", "conga",
          "bongo", "timbale", "kick", "tom", "crash", "rimshot", "claves", "cowbell"]


def load_split(path):
    rows = read_csv(path)
    if not rows:
        raise ValueError("Empty split")
    manifest = read_csv(ROOT / "manifest.csv")
    expected = {r["ruta_relativa"]: r for r in manifest}
    if len(expected) != len(manifest) or len(rows) != len(manifest):
        raise ValueError("Split and CC0 manifest differ")
    seen = set()
    partitions = collections.defaultdict(set)
    for r in rows:
        if r["ruta_relativa"] in seen or r["split"] not in ("train", "val", "test"):
            raise ValueError("Duplicate path or invalid partition")
        seen.add(r["ruta_relativa"])
        original = expected.get(r["ruta_relativa"])
        folder, instrument = source_group(r["ruta_relativa"])
        if (not original or not folder or r["source_group"] != folder or
                r["instrumento"] != instrument or original["instrumento"] != instrument or
                r["sha256"] != original["sha256"] or original["licencia"] != "CC0-1.0" or
                original["procedencia"] != f"{REPO}/tree/{REVISION}"):
            raise ValueError("Split is not derived from the verified CC0 manifest")
        if sha256(resolve_audio(r["ruta_relativa"])) != r["sha256"]:
            raise ValueError("Audio does not match split SHA-256")
        for key in ("cluster", "source_group", "sha256"):
            partitions[(key, r[key])].add(r["split"])
    if any(len(part) > 1 for part in partitions.values()):
        raise ValueError("Source, duplicate cluster or exact recording crosses partitions")
    return rows


def features(path):
    rate, signal = read_wav(path)
    return signal_features(rate, signal, path)


def signal_features(rate, signal, description="input"):
    signal = resample(signal, rate, 8000)
    peak = max(map(abs, signal), default=0.)
    if peak < 1e-8:
        raise ValueError(f"Silent sample: {description}")
    start = next(i for i, x in enumerate(signal) if abs(x) >= .1 * peak)
    x = signal[start:start+1024]
    x += [0.] * (1024 - len(x))
    energy = sum(a*a for a in x) + 1e-15
    result = []
    for hz in (80, 120, 180, 250, 350, 500, 700, 1000, 1400, 2000, 2800, 3600):
        coeff = 2 * math.cos(2 * math.pi * hz / 8000)
        q1 = q2 = 0.
        for sample in x:
            q0 = sample + coeff*q1 - q2
            q2, q1 = q1, q0
        result.append(math.log1p(max(0., q1*q1 + q2*q2 - coeff*q1*q2) / energy))
    for start in (0, 128, 256, 512, 768):
        result.append(math.log(1e-9 + sum(v*v for v in x[start:start+128])/energy))
    return result


def train(rows, destination):
    train_rows = [r for r in rows if r["split"] == "train"]
    if not train_rows:
        raise ValueError("No training recordings")
    sums, counts = {}, collections.Counter()
    for r in train_rows:
        v = features(resolve_audio(r["ruta_relativa"]))
        sums.setdefault(r["instrumento"], [0.] * len(v))
        sums[r["instrumento"]] = [a+b for a, b in zip(sums[r["instrumento"]], v)]
        counts[r["instrumento"]] += 1
    if len(counts) < 2:
        raise ValueError("Need at least two training classes")
    model = {"type": "nearest_centroid_v1", "classes": {
        k: [v/counts[k] for v in values] for k, values in sums.items()},
        "train_sha256": sorted(r["sha256"] for r in train_rows),
        "train_source_groups": sorted({r["source_group"] for r in train_rows}),
        "train_clusters": sorted({r["cluster"] for r in train_rows}),
        "training": "VCSL real recordings only; no mixtures or augmentations"}
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    Path(destination).write_text(json.dumps(model, sort_keys=True, indent=2) + "\n")
    print("Candidate trained:", dict(counts))


def predict(model, path):
    v = features(path)
    return closest(model, v)


def closest(model, v):
    return min(model["classes"], key=lambda k: (sum((a-b)**2 for a, b in zip(v, model["classes"][k])), k))


def baseline(executable, path, thresholds):
    rate, x = read_wav(path)
    x = resample(x, rate, 44100)
    if len(x) < 8 or len(x) > 44100*60:
        raise ValueError(f"Baseline input length unsupported: {path}")
    signal = struct.pack("<" + "f"*len(x), *x)
    payload = struct.pack("<I", len(x)) + signal + signal
    result = subprocess.run([executable, "--presence"], input=payload, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, check=True)
    if len(result.stdout) != 60:
        raise ValueError("Unexpected baseline output")
    scores = struct.unpack("<15f", result.stdout)
    if not all(math.isfinite(x) for x in scores):
        raise ValueError("Non-finite baseline score")
    i = max(range(15), key=lambda k: scores[k])
    return LABELS[i] if scores[i] >= thresholds[i] else "unknown"


def metrics(truth, predicted):
    labels = sorted(set(truth) | set(predicted))
    matrix = {actual: {guess: 0 for guess in labels} for actual in labels}
    for actual, guess in zip(truth, predicted):
        matrix[actual][guess] += 1
    stats = {}
    for label in labels:
        tp = matrix[label][label]
        support = sum(matrix[label].values())
        guessed = sum(matrix[x][label] for x in labels)
        p = tp/guessed if guessed else 0.
        r = tp/support if support else 0.
        stats[label] = {"support": support, "precision": p, "recall": r,
                        "f1": 2*p*r/(p+r) if p+r else 0.}
    return {"per_class": stats, "confusion_matrix": matrix}


def evaluate(rows, model_path, executable, output):
    model = json.loads(Path(model_path).read_text())
    if model.get("type") != "nearest_centroid_v1":
        raise ValueError("Unsupported candidate model")
    training = [r for r in rows if r["split"] == "train"]
    if (model.get("train_sha256") != sorted(r["sha256"] for r in training) or
            model.get("train_source_groups") != sorted({r["source_group"] for r in training}) or
            model.get("train_clusters") != sorted({r["cluster"] for r in training}) or
            set(model.get("classes", {})) != {r["instrumento"] for r in training}):
        raise ValueError("Candidate model provenance does not match the training partition")
    test = [r for r in rows if r["split"] == "test"]
    if not test:
        raise ValueError("No held-out source groups in test; metrics cannot be computed")
    for r in test:
        if (r["sha256"] in model["train_sha256"] or r["source_group"] in model["train_source_groups"] or
                r["cluster"] in model["train_clusters"]):
            raise ValueError("Test leakage against candidate training")
    run = subprocess.run([executable, "--thresholds"], check=True, stdout=subprocess.PIPE, text=True)
    thresholds = [float(x) for x in run.stdout.split()]
    if len(thresholds) != 15:
        raise ValueError("Unexpected baseline threshold count")
    truth, candidate, base = [], [], []
    for r in test:
        path = resolve_audio(r["ruta_relativa"])
        truth.append(r["instrumento"])
        candidate.append(predict(model, path))
        base.append(baseline(executable, path, thresholds))
    c, b = metrics(truth, candidate), metrics(truth, base)
    negatives = [i for i, label in enumerate(truth) if label in ("hi_hat", "shaker")]
    def false_hands(p):
        return sum(p[i] in ("conga", "bongo") for i in negatives)
    result = {"scope": "one-shot, source-folder-held-out; not independent-session validation",
              "candidate_model_sha256": hashlib.sha256(Path(model_path).read_bytes()).hexdigest(),
              "candidate_training_classes": sorted(model["classes"]),
              "candidate_training_source_groups": model["train_source_groups"],
              "baseline_binary_sha256": sha256(executable),
              "test_count": len(test), "test_source_groups": sorted({r["source_group"] for r in test}),
              "test_sha256": sorted(r["sha256"] for r in test),
              "candidate": c, "baseline": b,
              "hats_shakers": {"count": len(negatives), "candidate_false_hand": false_hands(candidate),
                               "baseline_false_hand": false_hands(base)},
              "timing": "not evaluated here"}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("Evaluated", len(test), "source-held-out recordings:", output)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    t = commands.add_parser("train")
    t.add_argument("--split", default=str(DATA / "splits.csv"))
    t.add_argument("--model", default=str(DATA / "candidate.json"))
    e = commands.add_parser("evaluate")
    e.add_argument("--split", default=str(DATA / "splits.csv"))
    e.add_argument("--model", default=str(DATA / "candidate.json"))
    e.add_argument("--baseline", required=True)
    e.add_argument("--output", default=str(DATA / "evaluation.json"))
    args = parser.parse_args()
    rows = load_split(args.split)
    if args.command == "train":
        train(rows, args.model)
    else:
        evaluate(rows, args.model, args.baseline, args.output)


if __name__ == "__main__":
    main()
