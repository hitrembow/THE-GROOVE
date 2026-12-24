"""Shared, dependency-free audio and provenance utilities for VCSL research."""
import csv
import hashlib
from pathlib import Path
import re
import wave

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REVISION = "c1ea7bcc3c7309650ab0da9d15c9cd1fbc4a4c7e"
REPO = "https://github.com/sgossner/VCSL"
FOLDERS = {
    "Membranophones/Struck Membranophones/Bongos": "bongo",
    "Membranophones/Struck Membranophones/Conga": "conga",
    "Membranophones/Struck Membranophones/Darbuka": "darbuka",
    "Idiophones/Struck Idiophones/Hi-Hat Cymbal": "hi_hat",
    "Idiophones/Struck Idiophones/Shaker - Legacy": "shaker",
    "Idiophones/Struck Idiophones/Shaker, Large": "shaker",
    "Idiophones/Struck Idiophones/Shaker, Small": "shaker",
    "Idiophones/Struck Idiophones/Claves": "claves",
    "Idiophones/Struck Idiophones/Cowbells": "cowbell",
    "Idiophones/Struck Idiophones/Agogo Bells": "agogo",
    "Idiophones/Struck Idiophones/Cabasa": "cabasa",
}


def source_group(path):
    """Conservative source group: one instrument folder, including its legacy subfolders."""
    for folder, label in FOLDERS.items():
        if path.startswith(folder + "/") and path.lower().endswith(".wav"):
            return folder, label
    return None, None


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_audio(relative):
    path = (DATA / "vcsl" / relative).resolve()
    root = (DATA / "vcsl").resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing or unsafe audio path: {relative}")
    return path


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        channels, width, rate, frames = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        if channels not in (1, 2) or width not in (2, 3, 4) or rate < 8000 or w.getcomptype() != "NONE":
            raise ValueError(f"Unsupported WAV: {path}")
        data = w.readframes(frames)
    if len(data) != frames * channels * width:
        raise ValueError(f"Truncated WAV: {path}")
    mono = []
    scale = float(1 << (width * 8 - 1))
    for i in range(0, len(data), width * channels):
        mono.append(sum(int.from_bytes(data[i+c*width:i+(c+1)*width], "little", signed=True)
                        for c in range(channels)) / (channels * scale))
    return rate, mono


def metadata(path):
    stem = Path(path).stem
    velocity = re.search(r"(?:^|_)(v(?:l)?\d+|ppp|pp|mp|mf|ff|fff|p|f)(?:_|$)", stem, re.I)
    parts = stem.split("_")
    articulation = next((p for p in parts[1:] if not re.fullmatch(r"(?:v(?:l)?\d+|rr\d+|mid|sum)", p, re.I)), "")
    return articulation, velocity.group(1) if velocity else ""


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def resample(samples, source, target=8000):
    count = int(len(samples) * target / source)
    if count <= 0:
        return []
    out = []
    for i in range(count):
        p = i * source / target
        j = int(p)
        t = p - j
        out.append(samples[j] * (1 - t) + samples[min(j + 1, len(samples)-1)] * t)
    return out
