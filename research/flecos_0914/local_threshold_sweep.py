"""Offline what-if for the detector's local threshold; production thresholds are NOT changed.

For several relaxation factors k, counts (a) ghost/overlap truth events that would be recovered on the
synthetic eval_timing loops and (b) extra detections on real hats/shakers/cabasa one-shots (VCSL CC0,
git-ignored data). A factor is only worth proposing if (a) grows without (b) growing.
"""
import argparse
import csv
import io
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ghost_overlap_diag import DEFAULT_DIR, reject_rows, read_rows  # noqa: E402

FACTORS = [1.0, 0.9, 0.8, 0.7, 0.6]
VCSL = HERE.parent / "vcsl_cc0" / "data"


def hits(baseline, wav):
    out = subprocess.run([baseline, "--onset-reject", str(wav)], check=True, capture_output=True, text=True).stdout
    return [int(r["sample"]) for r in csv.DictReader(io.StringIO(out)) if r["kind"] == "hit"]


def recovered(rejected, k, taken, minsep):
    """Local rejections that would pass at factor k and are not within minsep of an existing/accepted hit."""
    extra = []
    for r in sorted((r for r in rejected if r["reason"] == "local" and r["ratio"] >= k * r["needed"]), key=lambda r: r["sample"]):
        if all(abs(r["sample"] - s) >= minsep for s in taken + extra):
            extra.append(r["sample"])
    return extra


def sweep(baseline, timing_dir=DEFAULT_DIR):
    manifest = json.loads((Path(timing_dir) / "manifest.json").read_text())
    result = {"factors": {}}
    loops = []
    for loop in manifest["loops"]:
        truth = [dict(r, s=int(r["onset_sample"])) for r in read_rows(Path(timing_dir) / f"{loop['name']}.truth.csv")]
        wav = Path(timing_dir) / f"{loop['name']}.wav"
        loops.append((truth, hits(baseline, wav), reject_rows(baseline, wav)))
    shots = []
    for r in read_rows(VCSL / "splits.csv") if (VCSL / "splits.csv").exists() else []:
        if r["instrumento"] in ("hi_hat", "shaker", "cabasa"):
            wav = VCSL / "vcsl" / r["ruta_relativa"]
            shots.append((hits(baseline, wav), reject_rows(baseline, wav)))
    for k in FACTORS:
        gained = {}
        window = 25 * 44.1
        for truth, found, rejected in loops:
            extra = recovered(rejected, k, found, int(.028 * 44100)) if k < 1 else []
            for t in truth:
                if t["role"] in ("ghost", "overlap_layer", "flam_ghost") and not any(abs(t["s"] - s) <= window for s in found):
                    if any(abs(t["s"] - s) <= window for s in extra):
                        gained[t["role"]] = gained.get(t["role"], 0) + 1
            gained["spurious_extra"] = gained.get("spurious_extra", 0) + sum(
                1 for s in extra if not any(abs(t["s"] - s) <= window for t in truth))
        fp = sum(len(recovered(rej, k, found, int(.020 * 44100))) if k < 1 else 0 for found, rej in shots)
        result["factors"][str(k)] = {"synthetic_loops": gained, "real_hat_shaker_extra_detections": fp,
                                     "real_hat_shaker_files": len(shots)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    out = json.dumps(sweep(args.baseline), indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(out + "\n")
    print(out)
