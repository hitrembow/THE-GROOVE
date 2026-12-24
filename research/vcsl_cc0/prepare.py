"""Fetch pinned CC0 samples, build a manifest, and split by source and duplicates."""
import argparse
import collections
import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
import urllib.parse
import urllib.request

from common import DATA, FOLDERS, REPO, REVISION, metadata, read_csv, read_wav, resolve_audio, resample, sha256, source_group, write_csv

TREE_URL = f"https://api.github.com/repos/sgossner/VCSL/git/trees/{REVISION}?recursive=1"
LICENSE_BLOB = "0e259d42c996742e9e3cba14c677129b2c1b6311"
README_BLOB = "655eaa2be2a415dfa526bf6e7729aa40590ac0e8"
FIELDS = ["ruta_relativa", "instrumento", "articulacion", "velocidad", "procedencia", "licencia", "sample_rate", "sha256"]


def fetch_url(url):
    request = urllib.request.Request(url, headers={"User-Agent": "the-groove-vcsl-research", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(request, timeout=90) as response:
        return response.read()


def blob_sha(data):
    # Verify the exact bytes against the pinned upstream Git tree.
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def audit_tree(tree):
    if tree.get("truncated") or tree.get("sha") != REVISION:
        raise ValueError("Incomplete or unexpected upstream tree")
    blobs = {e["path"]: e for e in tree["tree"] if e["type"] == "blob"}
    if blobs.get("LICENSE", {}).get("sha") != LICENSE_BLOB or blobs.get("README.md", {}).get("sha") != README_BLOB:
        raise ValueError("Pinned CC0 license or collection declaration changed")
    exceptions = [p for p in blobs if p not in ("LICENSE", "README.md") and
                  (Path(p).name.lower().startswith(("license", "licence", "copyright")) or
                   Path(p).name.lower() in ("readme", "readme.md", "readme.txt"))]
    if exceptions:
        raise ValueError("Unreviewed license or provenance documents: " + ", ".join(exceptions))
    return [e for p, e in sorted(blobs.items()) if source_group(p)[0]]


def download(entry):
    relative = entry["path"]
    target = DATA / "vcsl" / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        content = target.read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/sgossner/VCSL/{REVISION}/" + urllib.parse.quote(relative)
        content = fetch_url(url)
    if len(content) != entry["size"] or blob_sha(content) != entry["sha"]:
        raise ValueError(f"Upstream object mismatch: {relative}")
    if not target.exists():
        target.write_bytes(content)
    rate, _ = read_wav(target)
    _, instrument = source_group(relative)
    articulation, velocity = metadata(relative)
    return dict(ruta_relativa=relative, instrumento=instrument, articulacion=articulation,
                velocidad=velocity, procedencia=f"{REPO}/tree/{REVISION}", licencia="CC0-1.0",
                sample_rate=rate, sha256=sha256(target))


def prepare(tree_path, manifest):
    tree = json.loads(Path(tree_path).read_text(encoding="utf-8")) if tree_path else json.loads(fetch_url(TREE_URL))
    entries = audit_tree(tree)
    if not entries:
        raise ValueError("No matching licensed audio files")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(download, entries))
    write_csv(manifest, FIELDS, rows)
    print("Verified", len(rows), "WAVs:", dict(collections.Counter(r["instrumento"] for r in rows)))


def fingerprint(path):
    rate, mono = read_wav(path)
    x = resample(mono, rate, 2000)
    if not x:
        return []
    peak = max(map(abs, x))
    if peak < 1e-8:
        return []
    start = next((i for i, value in enumerate(x) if abs(value) >= peak * .1), 0)
    v = x[start:start+300]
    v += [0.] * (300-len(v))
    norm = math.sqrt(sum(t*t for t in v))
    return [t/norm for t in v] if norm else []


def split(manifest, output):
    rows = read_csv(manifest)
    if not rows:
        raise ValueError("Empty manifest")
    groups = []
    fingerprints = []
    for row in rows:
        path = resolve_audio(row["ruta_relativa"])
        folder, instrument = source_group(row["ruta_relativa"])
        if (not folder or row["instrumento"] != instrument or row["licencia"] != "CC0-1.0" or
                row["procedencia"] != f"{REPO}/tree/{REVISION}" or sha256(path) != row["sha256"]):
            raise ValueError(f"Manifest verification failed: {path}")
        groups.append(folder)
        fingerprints.append(fingerprint(path))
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
    first_group, first_hash = {}, {}
    exact = near = 0
    for i, row in enumerate(rows):
        if groups[i] in first_group:
            union(i, first_group[groups[i]])
        else:
            first_group[groups[i]] = i
        if row["sha256"] in first_hash:
            union(i, first_hash[row["sha256"]])
            exact += 1
        else:
            first_hash[row["sha256"]] = i
        if fingerprints[i]:
            for j in range(i):
                if fingerprints[j] and abs(sum(a*b for a, b in zip(fingerprints[i], fingerprints[j]))) >= .995:
                    if find(i) != find(j):
                        near += 1
                    union(i, j)
    members = collections.defaultdict(list)
    for i in range(len(rows)):
        members[find(i)].append(i)
    clusters = [(min(rows[i]["ruta_relativa"] for i in ids), ids) for ids in members.values()]
    clusters.sort(key=lambda x: hashlib.sha256(x[0].encode()).digest())
    if len(clusters) < 3:
        raise ValueError("At least three independent source clusters are required")
    val_count = max(1, len(clusters)//5)
    test_count = max(1, len(clusters)//5)
    result = []
    for index, (identity, ids) in enumerate(clusters):
        partition = "test" if index < test_count else "val" if index < test_count+val_count else "train"
        for i in ids:
            result.append({"ruta_relativa": rows[i]["ruta_relativa"], "instrumento": rows[i]["instrumento"],
                           "source_group": groups[i], "cluster": identity, "split": partition,
                           "sha256": rows[i]["sha256"]})
    write_csv(output, ["ruta_relativa", "instrumento", "source_group", "cluster", "split", "sha256"],
              sorted(result, key=lambda x: x["ruta_relativa"]))
    count = collections.Counter((x["instrumento"], x["split"]) for x in result)
    print("Exact duplicate files:", exact, "cross-group near-duplicate links:", near)
    for label in sorted({x["instrumento"] for x in result}):
        print(label, *(f"{part}={count[label, part]}" for part in ("train", "val", "test")))
    print("Same-folder recordings never cross splits; missing class partitions cannot be evaluated.")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--tree", help="Optional JSON tree for the pinned commit")
    fetch.add_argument("--manifest", default=str(Path(__file__).with_name("manifest.csv")))
    sp = commands.add_parser("split")
    sp.add_argument("--manifest", default=str(Path(__file__).with_name("manifest.csv")))
    sp.add_argument("--output", default=str(DATA / "splits.csv"))
    args = parser.parse_args()
    if args.command == "fetch":
        prepare(args.tree, args.manifest)
    else:
        split(args.manifest, args.output)


if __name__ == "__main__":
    main()
