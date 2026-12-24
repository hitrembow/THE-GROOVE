"""Local-only inventory and source-disjoint instrument classification experiment."""
import argparse
import collections
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import wave

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "vcsl_cc0"))
from experiment import calibrate, metrics, prediction, raw_prediction  # noqa: E402
from classify import LABELS  # noqa: E402
from common import resample  # noqa: E402

RATE = 16000
BLOCK = 4096
AUDIO_EXTENSIONS = {".wav", ".wave", ".aif", ".aiff", ".aifc", ".flac", ".mp3", ".m4a",
                    ".mp4", ".ogg", ".opus", ".aac", ".wma", ".alac", ".caf", ".aifc",
                    ".snd", ".au", ".amr", ".ape", ".wv"}
NON_AUDIO_EXTENSIONS = {".txt", ".md", ".pdf", ".json", ".csv", ".xml", ".nfo", ".jpg",
                        ".jpeg", ".png", ".gif", ".webp", ".ini", ".db", ".sfk", ".html"}
MANIFEST_FIELDS = ["relative_path", "size_bytes", "sha256", "folder", "media_status",
                   "duration_seconds", "sample_rate", "channels", "inferred_label", "detail"]
ANNOTATION_FIELDS = ["relative_path", "sha256", "source_id", "source_verified",
                     "label", "label_verified", "label_scope"]
HAND = {"bongo", "conga", "timbale", "hand_drum"}


class PipelineError(Exception):
    pass


def digest(path):
    result = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def infer_label(path):
    text = re.sub(r"[^a-z0-9]+", " ", str(path).lower())
    aliases = {"bongo": r"\bbongos?\b", "conga": r"\bcongas?\b",
               "timbale": r"\btimbal(?:es)?\b", "hand_drum": r"\bhand drums?\b",
               "hi_hat": r"\b(?:hi hats?|hihats?)\b", "shaker": r"\bshakers?\b",
               "bass": r"\b(?:bass|sub)\b", "kick": r"\bkicks?\b",
               "clap": r"\bclaps?\b", "snare": r"\bsnares?\b",
               "tom": r"\btoms?\b", "cowbell": r"\bcowbells?\b", "claves": r"\bclaves?\b"}
    found = [label for label, pattern in aliases.items() if re.search(pattern, text)]
    return found[0] if len(found) == 1 else "unknown"


def native_probe(path):
    with wave.open(str(path), "rb") as stream:
        if stream.getcomptype() != "NONE" or stream.getsampwidth() not in (1, 2, 3, 4):
            raise ValueError("Unsupported PCM WAV")
        rate = stream.getframerate()
        if rate <= 0 or stream.getnchannels() < 1:
            raise ValueError("Invalid WAV format")
        return stream.getnframes() / rate, rate, stream.getnchannels()


def probe(path):
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        result = subprocess.run([ffprobe, "-v", "error", "-select_streams", "a:0",
                                 "-show_entries", "stream=sample_rate,channels,duration:format=duration",
                                 "-of", "json", str(path)], capture_output=True, text=True)
        if result.returncode == 0:
            info = json.loads(result.stdout)
            streams = info.get("streams", [])
            if not streams:
                return "not_audio", "", "", "", ""
            stream = streams[0]
            duration = stream.get("duration")
            if duration in (None, "", "N/A"):
                duration = info.get("format", {}).get("duration") or ""
            rate, channels = stream.get("sample_rate", ""), stream.get("channels", "")
            try:
                valid = math.isfinite(float(duration)) and float(duration) >= 0 and int(rate) > 0 and int(channels) > 0
            except (TypeError, ValueError):
                valid = False
            if not valid:
                return "probe_error", duration, rate, channels, "Missing duration, sample rate or channels"
            return "audio", duration, rate, channels, ""
        if path.suffix.lower() in NON_AUDIO_EXTENSIONS or path.name == ".DS_Store":
            return "not_audio", "", "", "", ""
        if path.suffix.lower() not in AUDIO_EXTENSIONS:
            return "unclassified", "", "", "", "ffprobe could not identify this file"
        return "probe_error", "", "", "", result.stderr.strip()[:500]
    try:
        duration, rate, channels = native_probe(path)
        return "audio", duration, rate, channels, ""
    except (wave.Error, EOFError, ValueError, OSError) as exc:
        if path.suffix.lower() in NON_AUDIO_EXTENSIONS or path.name == ".DS_Store":
            return "not_audio", "", "", "", ""
        status = "decoder_unavailable" if path.suffix.lower() in AUDIO_EXTENSIONS else "unclassified"
        return status, "", "", "", f"PCM WAV probe failed; install ffmpeg/ffprobe: {exc}"


def inventory(bank):
    rows = []
    def walk_error(exc):
        raise PipelineError(f"Cannot enumerate entire bank: {exc}")
    for folder, dirs, names in os.walk(bank, followlinks=False, onerror=walk_error):
        for name in dirs:
            if (Path(folder) / name).is_symlink():
                raise PipelineError(f"Symlink directory requires explicit inclusion: {Path(folder) / name}")
        dirs.sort()
        for name in sorted(names):
            path = Path(folder) / name
            relative = path.relative_to(bank).as_posix()
            try:
                if path.is_symlink() and not path.resolve(strict=True).is_relative_to(bank):
                    raise OSError("Symlink target is outside the bank")
                info = path.stat()
                if not stat.S_ISREG(info.st_mode):
                    raise OSError("Not a regular file")
                size = info.st_size
                file_hash = digest(path)
                status, duration, rate, channels, detail = probe(path)
            except OSError as exc:
                size, file_hash, status, duration, rate, channels, detail = "", "", "read_error", "", "", "", str(exc)
            rows.append({"relative_path": relative, "size_bytes": size, "sha256": file_hash,
                         "folder": str(Path(relative).parent), "media_status": status,
                         "duration_seconds": duration, "sample_rate": rate, "channels": channels,
                         "inferred_label": infer_label(relative), "detail": detail})
    if not rows:
        raise PipelineError("Bank directory contains no files")
    return rows


def template(rows):
    return [{"relative_path": r["relative_path"], "sha256": r["sha256"],
             "source_id": "", "source_verified": "no", "label": r["inferred_label"],
             "label_verified": "no", "label_scope": "unknown"}
            for r in rows if r["media_status"] != "not_audio"]


def annotations(rows, filename):
    items = read_csv(filename)
    expected = {r["relative_path"]: r for r in rows if r["media_status"] != "not_audio"}
    if len(items) != len(expected) or len({r.get("relative_path") for r in items}) != len(items):
        raise PipelineError("Annotation CSV must contain every indexed audio/unclassified file exactly once")
    by_path = {}
    hash_labels = collections.defaultdict(lambda: {"exclusive": set(), "mixed": set()})
    for item in items:
        if any(field not in item for field in ANNOTATION_FIELDS):
            raise PipelineError("Annotation CSV is missing required columns")
        original = expected.get(item["relative_path"])
        if original is None or item["sha256"] != original["sha256"] or not item["sha256"]:
            raise PipelineError("Annotations do not match current inventory paths and SHA-256")
        if item["source_verified"] not in ("yes", "no") or item["label_verified"] not in ("yes", "no"):
            raise PipelineError("Verification fields must be yes or no")
        if item["label_scope"] not in ("exclusive", "mixed", "unknown"):
            raise PipelineError("label_scope must be exclusive, mixed or unknown")
        if item["source_verified"] == "yes" and not item["source_id"].strip():
            raise PipelineError("Verified source requires a source_id")
        positives = [value.strip() for value in item["label"].split("|")]
        if item["label_verified"] == "yes" and (
                not positives or any(value == "unknown" or not re.fullmatch(r"[a-z0-9][a-z0-9_]{0,63}", value)
                                     for value in positives) or
                len(positives) != len(set(positives)) or
                (item["label_scope"] == "exclusive" and len(positives) != 1)):
            raise PipelineError("Verified labels must be unique canonical instruments; exclusive requires one")
        if item["label_scope"] == "exclusive" and item["label_verified"] != "yes":
            raise PipelineError("An exclusive label must be verified")
        if item["label_verified"] == "yes" and item["label_scope"] in ("exclusive", "mixed"):
            hash_labels[item["sha256"]][item["label_scope"]].update(positives)
            item["label"] = "|".join(positives)
        by_path[item["relative_path"]] = item
    for values in hash_labels.values():
        if len(values["exclusive"]) > 1 or (values["exclusive"] and values["mixed"] - values["exclusive"]):
            raise PipelineError("Identical audio has conflicting verified exclusive labels")
    return by_path


def group_split(rows, labels, fingerprints=None):
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a
    keys = {}
    for i, row in enumerate(rows):
        annotation = labels[row["relative_path"]]
        ids = [("folder", row["folder"]), ("sha256", row["sha256"])]
        if annotation["source_verified"] == "yes":
            ids.append(("source", annotation["source_id"].strip()))
        for key in ids:
            if key in keys:
                union(i, keys[key])
            else:
                keys[key] = i
        signature = (fingerprints or {}).get(row["relative_path"])
        if signature:
            for j in range(i):
                other = fingerprints.get(rows[j]["relative_path"])
                if other and abs(sum(a*b for a, b in zip(signature, other))) >= .995:
                    union(i, j)
    groups = collections.defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    def eligible(i):
        a = labels[rows[i]["relative_path"]]
        return a["label_verified"] == "yes" and a["source_verified"] == "yes" and a["label_scope"] == "exclusive"
    group_labels = {g: {labels[rows[i]["relative_path"]]["label"] for i in ids if eligible(i)}
                    for g, ids in groups.items()}
    frequency = collections.Counter(label for values in group_labels.values() for label in values)
    order = sorted(groups, key=lambda g: (
        min((frequency[label] for label in group_labels[g]), default=float("inf")),
        hashlib.sha256(min(rows[i]["relative_path"] for i in groups[g]).encode()).hexdigest()))
    counts = collections.Counter()
    class_groups = collections.Counter()
    assignments = {}
    for group in order:
        def rank(part):
            new_classes = sum(class_groups[(label, part)] == 0 for label in group_labels[group])
            target = {"train": .6, "val": .2, "test": .2}[part]
            return (new_classes, -counts[part] / target, part == "train", part == "val")
        part = max(("train", "val", "test"), key=rank)
        counts[part] += 1
        assignments[group] = part
        for label in group_labels[group]:
            class_groups[(label, part)] += 1
    result = []
    for group, ids in groups.items():
        group_id = min(rows[i]["relative_path"] for i in ids)
        for i in ids:
            row = rows[i]
            info = labels[row["relative_path"]]
            result.append({"relative_path": row["relative_path"], "sha256": row["sha256"],
                           "group": group_id, "split": assignments[group], "label": info["label"],
                           "eligible": eligible(i)})
    return sorted(result, key=lambda r: r["relative_path"])


def pcm_blocks(path):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        with tempfile.TemporaryFile() as errors:
            proc = subprocess.Popen([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", str(path),
                                     "-map", "0:a:0", "-ac", "1", "-ar", str(RATE),
                                     "-f", "s16le", "pipe:1"], stdout=subprocess.PIPE, stderr=errors)
            try:
                while True:
                    data = proc.stdout.read(BLOCK * 2)
                    if not data:
                        break
                    if len(data) % 2:
                        raise PipelineError(f"Truncated PCM output: {path}")
                    yield [x / 32768. for x in struct.unpack("<" + "h" * (len(data)//2), data)]
                if proc.wait() != 0:
                    errors.seek(0)
                    raise PipelineError(f"Decoder failed for {path}: {errors.read(1000).decode(errors='replace')}")
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
                proc.stdout.close()
        return
    try:
        with wave.open(str(path), "rb") as stream:
            rate, width, channels = stream.getframerate(), stream.getsampwidth(), stream.getnchannels()
            if stream.getcomptype() != "NONE" or width not in (1, 2, 3, 4) or rate <= 0 or channels < 1:
                raise PipelineError(f"Unsupported WAV; install ffmpeg: {path}")
            chunk = max(1, round(BLOCK * rate / RATE))
            expected_frames = stream.getnframes()
            frames_read = 0
            while True:
                data = stream.readframes(chunk)
                if not data:
                    break
                frame_bytes = width * channels
                if len(data) % frame_bytes:
                    raise PipelineError(f"Truncated PCM WAV: {path}")
                frames_read += len(data) // frame_bytes
                scale = float(1 << (width * 8 - 1))
                mono = []
                for i in range(0, len(data), frame_bytes):
                    values = []
                    for channel in range(channels):
                        sample = data[i + channel*width:i + (channel+1)*width]
                        values.append((sample[0] - 128) if width == 1 else int.from_bytes(sample, "little", signed=True))
                    mono.append(sum(values) / (channels * scale))
                converted = resample(mono, rate, RATE)
                yield converted if converted else mono[:1]
            if frames_read != expected_frames:
                raise PipelineError(f"Truncated PCM WAV: {path}")
    except (wave.Error, EOFError, OSError) as exc:
        raise PipelineError(f"Cannot decode {path}; install ffmpeg: {exc}") from exc


def vector(samples):
    x = (samples + [0.] * BLOCK)[:BLOCK]
    energy = sum(a*a for a in x) + 1e-15
    result = []
    for hz in (90, 150, 250, 400, 700, 1200, 2000, 3200, 4800, 6500):
        coeff = 2 * math.cos(2 * math.pi * hz / RATE)
        q1 = q2 = 0.
        for value in x:
            q0 = value + coeff*q1 - q2
            q2, q1 = q1, q0
        result.append(math.log1p(max(0., q1*q1 + q2*q2 - coeff*q1*q2) / energy))
    result.extend((math.log(energy / BLOCK + 1e-12),
                   sum(abs(x[i]-x[i-1]) for i in range(1, BLOCK)) / BLOCK))
    return result


class Baseline:
    def __init__(self, path):
        self.path = path
        run = subprocess.run([path, "--thresholds"], capture_output=True, text=True, check=True)
        self.thresholds = [float(x) for x in run.stdout.split()]
        if len(self.thresholds) != 15 or not all(math.isfinite(x) for x in self.thresholds):
            raise PipelineError("Baseline returned invalid thresholds")
        self.errors = tempfile.TemporaryFile()
        self.proc = subprocess.Popen([path, "--presence"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.errors)

    def scores(self, samples):
        x = resample(samples, RATE, 44100)
        x += [0.] * max(0, 8-len(x))
        signal = struct.pack("<" + "f"*len(x), *x)
        try:
            self.proc.stdin.write(struct.pack("<I", len(x)) + signal + signal)
            self.proc.stdin.flush()
            data = self.proc.stdout.read(60)
        except (BrokenPipeError, OSError) as exc:
            raise PipelineError(f"Baseline pipe failed: {exc}") from exc
        if len(data) != 60:
            raise PipelineError("Baseline returned incomplete scores")
        values = struct.unpack("<15f", data)
        if not all(math.isfinite(x) for x in values):
            raise PipelineError("Baseline returned non-finite scores")
        return values

    def close(self):
        self.proc.stdin.close()
        status = self.proc.wait()
        self.proc.stdout.close()
        self.errors.seek(0)
        detail = self.errors.read(1000).decode(errors="replace")
        self.errors.close()
        if status:
            raise PipelineError(f"Baseline failed: {detail}")


def extract(path, expected_hash, baseline):
    if digest(path) != expected_hash:
        raise PipelineError(f"Audio changed after inventory: {path}")
    total = None
    scores = [0.] * 15
    count = 0
    frames = 0
    signature = None
    for block in pcm_blocks(path):
        if not block:
            continue
        if signature is None:
            sample = block[::8][:512]
            norm = math.sqrt(sum(x*x for x in sample))
            if norm > 1e-7:
                signature = [x/norm for x in sample]
        v = vector(block)
        weight = len(block)
        total = [x*weight for x in v] if total is None else [a+b*weight for a, b in zip(total, v)]
        values = baseline.scores(block)
        scores = [a+b*weight for a, b in zip(scores, values)]
        count += 1
        frames += weight
    if not count:
        raise PipelineError(f"Audio has no decodable samples: {path}")
    if digest(path) != expected_hash:
        raise PipelineError(f"Audio changed during decoding: {path}")
    scores = [x/frames for x in scores]
    index = max(range(15), key=lambda k: scores[k])
    name = LABELS[index] if scores[index] >= baseline.thresholds[index] else "unknown"
    if name in ("open_hat", "closed_hat"):
        name = "hi_hat"
    return [x/frames for x in total], name, count, signature


def fit(train, embeddings):
    if len({label for r in train for label in r["train_labels"]}) < 2:
        raise PipelineError("Need at least two verified positive classes in train")
    vectors = [embeddings[r["relative_path"]] for r in train]
    mean = [sum(v[i] for v in vectors)/len(vectors) for i in range(len(vectors[0]))]
    scale = [max(1e-6, math.sqrt(sum((v[i]-mean[i])**2 for v in vectors)/len(vectors)))
             for i in range(len(mean))]
    grouped = collections.defaultdict(list)
    for row, v in zip(train, vectors):
        normalized = [(x-m)/s for x, m, s in zip(v, mean, scale)]
        for label in row["train_labels"]:
            grouped[label].append(normalized)
    centres = {label: [sum(v[i] for v in values)/len(values) for i in range(len(mean))]
               for label, values in grouped.items()}
    return {"type": "local_bank_centroid_v1", "mean": mean, "scale": scale,
            "centres": centres, "thresholds": {}, "calibration": {},
            "feature_config": "full-file, 16kHz mono, 4096-frame windows, 10 bands and envelope",
            "train_sha256": sorted(r["sha256"] for r in train),
            "train_positive_labels": [{"sha256": r["sha256"], "labels": r["train_labels"]} for r in train]}


def run(args, bank, output, save):
    rows = inventory(bank)
    write_csv(output / "manifest.csv", MANIFEST_FIELDS, rows)
    counts = dict(collections.Counter(r["media_status"] for r in rows))
    template_path = output / "annotations-template.csv"
    if not template_path.exists():
        write_csv(template_path, ANNOTATION_FIELDS, template(rows))
    if not args.annotations:
        save({"status": "awaiting_annotations", "inventory": counts,
              "reason": "Review annotations-template.csv; inferred labels are not ground truth."})
        print("Inventory:", counts, "Review:", template_path)
        return
    problems = [r for r in rows if r["media_status"] not in ("audio", "not_audio")]
    if problems:
        save({"status": "blocked", "inventory": counts, "reason": "Undecodable or unclassified files",
              "problem_count": len(problems)})
        raise PipelineError("Inventory includes undecodable/unclassified files; see manifest.csv")
    if not args.baseline or not Path(args.baseline).is_file():
        raise PipelineError("A compiled --baseline groove_cli is required for evaluation")
    annotations_hash = digest(args.annotations)
    info = annotations(rows, args.annotations)
    if digest(args.annotations) != annotations_hash:
        raise PipelineError("Annotations changed while reading them")
    audio = [r for r in rows if r["media_status"] == "audio"]
    if not audio:
        raise PipelineError("No audio files were decoded")
    baseline_hash = digest(args.baseline)
    base = Baseline(args.baseline)
    embeddings, base_labels, blocks, fingerprints = {}, {}, {}, {}
    try:
        for row in audio:
            path = bank / row["relative_path"]
            (embeddings[row["relative_path"]], base_labels[row["relative_path"]],
             blocks[row["relative_path"]], fingerprints[row["relative_path"]]) = \
                extract(path, row["sha256"], base)
    finally:
        base.close()
    if digest(args.baseline) != baseline_hash or digest(args.annotations) != annotations_hash:
        raise PipelineError("Baseline or annotations changed during processing")
    current = inventory(bank)
    snapshot = lambda entries: [(r["relative_path"], r["sha256"], r["media_status"]) for r in entries]
    if snapshot(current) != snapshot(rows):
        raise PipelineError("Bank contents changed during processing; rerun the inventory")
    split = group_split(audio, info, fingerprints)
    write_csv(output / "splits.csv", ["relative_path", "sha256", "group", "split", "label", "eligible"], split)
    qualified = [r for r in split if r["eligible"]]
    train = []
    for row in split:
        annotation = info[row["relative_path"]]
        if (row["split"] == "train" and annotation["source_verified"] == "yes" and
                annotation["label_verified"] == "yes" and annotation["label_scope"] in ("exclusive", "mixed")):
            train.append(dict(row, train_labels=annotation["label"].split("|")))
    val = [r for r in qualified if r["split"] == "val"]
    test = [r for r in qualified if r["split"] == "test"]
    if len({label for r in train for label in r["train_labels"]}) < 2 or not val or not test:
        save({"status": "insufficient_verified_data", "inventory": counts,
              "processed_audio": len(embeddings),
              "verified": {"train": len(train), "val": len(val), "test": len(test)},
              "reason": "Need at least two training classes and verified validation/test sources."})
        raise PipelineError("Insufficient independent verified train/validation/test data; see splits.csv")
    model = fit(train, embeddings)
    scored = [(r["label"], *raw_prediction(model, embeddings[r["relative_path"]])) for r in val]
    calibrate(model, scored)
    truth = [r["label"] for r in test]
    candidate = [prediction(model, embeddings[r["relative_path"]])[0] for r in test]
    baseline = [base_labels[r["relative_path"]] for r in test]
    candidates = metrics(truth, candidate)
    baseline_metrics = metrics(truth, baseline)
    support = collections.defaultdict(lambda: collections.defaultdict(set))
    for row in train:
        for label in row["train_labels"]:
            support[label]["train"].add(row["group"])
    for row in val + test:
        support[row["label"]][row["split"]].add(row["group"])
    decisions = {}
    for label in sorted(support):
        stats = candidates["per_class"].get(label)
        if (not stats or any(not support[label][part] for part in ("train", "val", "test")) or
                not stats["support"] or len(test) == stats["support"]):
            decisions[label] = "not_evaluable_missing_source_or_test_support"
        elif stats["precision"] is not None and all(stats[k] >= .8 for k in ("precision", "recall", "f1")):
            decisions[label] = "at_least_80_percent_observed_not_approved"
        else:
            decisions[label] = "below_80_percent"
    write_csv(output / "test_predictions.csv", ["relative_path", "sha256", "group", "truth",
                                                "candidate", "nearest_unverified",
                                                "similarity_not_probability", "baseline"],
              [{"relative_path": r["relative_path"], "sha256": r["sha256"], "group": r["group"],
                "truth": r["label"], "candidate": prediction(model, embeddings[r["relative_path"]])[0],
                "nearest_unverified": prediction(model, embeddings[r["relative_path"]])[1],
                "similarity_not_probability": prediction(model, embeddings[r["relative_path"]])[2],
                "baseline": base_labels[r["relative_path"]]} for r in test])
    train_paths = {r["relative_path"] for r in train}
    write_csv(output / "consistency.csv", ["relative_path", "split", "used_for_training", "candidate", "nearest_unverified",
                                           "similarity_not_probability", "baseline", "blocks"],
              [{"relative_path": r["relative_path"], "split": r["split"],
                "used_for_training": r["relative_path"] in train_paths,
                "candidate": prediction(model, embeddings[r["relative_path"]])[0],
                "nearest_unverified": prediction(model, embeddings[r["relative_path"]])[1],
                "similarity_not_probability": prediction(model, embeddings[r["relative_path"]])[2],
                "baseline": base_labels[r["relative_path"]], "blocks": blocks[r["relative_path"]]}
               for r in split if not r["eligible"]])
    model["val_sha256"] = sorted(r["sha256"] for r in val)
    model_path = output / "model.json"
    model_path.write_text(json.dumps(model, indent=2, sort_keys=True) + "\n")
    ffmpeg = shutil.which("ffmpeg")
    decoder = subprocess.run([ffmpeg, "-version"], check=True, capture_output=True, text=True).stdout.splitlines()[0] \
        if ffmpeg else "Python wave PCM WAV fallback"
    save({"status": "completed", "inventory": counts, "processed_audio": len(embeddings),
          "verified": {"train": len(train), "val": len(val), "test": len(test)},
          "unverified_or_mixed": len(split)-len(qualified),
          "source_support": {k: {part: len(v.get(part, set())) for part in ("train", "val", "test")}
                             for k, v in support.items()},
          "candidate": candidates, "baseline": baseline_metrics, "calibration": model["calibration"],
          "class_results": decisions, "baseline_sha256": baseline_hash,
          "baseline_supported_labels": sorted((set(LABELS) - {"open_hat", "closed_hat"}) | {"hi_hat"}),
          "model_sha256": digest(model_path), "annotations_sha256": annotations_hash,
          "manifest_sha256": digest(output / "manifest.csv"), "splits_sha256": digest(output / "splits.csv"),
          "toolchain": {"python": sys.version, "decoder": decoder},
          "warning": "Human labels/source IDs and exclusive-scope attestations are not independently verified; "
                     "partial fingerprints cannot detect all altered or cropped duplicates. "
                     "File-level scores do not measure event timing or mixed-loop separation."})
    print("Completed:", len(embeddings), "audio files; metrics:", output / "metrics.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bank-dir", required=True)
    p.add_argument("--baseline", help="Path to compiled groove_cli")
    p.add_argument("--annotations", help="Reviewed annotations CSV")
    p.add_argument("--output-dir", default=str(ROOT / "data"))
    args = p.parse_args()
    bank = Path(args.bank_dir).expanduser().resolve(strict=True)
    output = Path(args.output_dir).expanduser().resolve()
    if not bank.is_dir():
        raise PipelineError("Bank path must be a directory")
    if output == bank or output.is_relative_to(bank):
        raise PipelineError("Output directory must be outside the bank")
    repository = ROOT.parent.parent.resolve()
    if output.is_relative_to(repository) and not output.is_relative_to((ROOT / "data").resolve()):
        raise PipelineError("Inside the repository, output is restricted to ignored research/local_bank/data")
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "metrics.json"
    def save(result):
        result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    save({"status": "running"})
    try:
        run(args, bank, output, save)
    except (PipelineError, OSError, subprocess.SubprocessError, ValueError) as exc:
        current = json.loads(result_path.read_text())
        if current.get("status") not in ("blocked", "insufficient_verified_data"):
            save({"status": "failed", "reason": str(exc)})
        raise


if __name__ == "__main__":
    try:
        main()
    except (PipelineError, OSError, subprocess.SubprocessError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
