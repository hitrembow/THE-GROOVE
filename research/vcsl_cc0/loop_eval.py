"""Run production diagnostics on a local independent loop without claiming accuracy."""
import argparse
import csv
import io
import json
import subprocess
from pathlib import Path

from classify import closest, signal_features
from common import read_wav, sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Local WAV; not copied or uploaded")
    p.add_argument("--bpm", required=True, type=float)
    p.add_argument("--baseline", required=True, help="Path to groove_cli")
    p.add_argument("--model", help="Optional centroid model for baseline raw event windows")
    p.add_argument("--output", required=True, help="Output CSV path")
    args = p.parse_args()
    result = subprocess.run([args.baseline, "--instrument-diagnostics", args.input, str(args.bpm)],
                            check=True, text=True, capture_output=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    data = list(csv.DictReader(io.StringIO(result.stdout)))
    fields = result.stdout.splitlines()[0].split(",")
    if args.model:
        model = json.loads(Path(args.model).read_text())
        if model.get("type") != "nearest_centroid_v1" or not model.get("classes"):
            raise ValueError("Unsupported candidate model")
        rate, samples = read_wav(args.input)
        fields.append("candidate_instrument")
        for row in data:
            row["candidate_instrument"] = ""
            if row["stage"] == "raw":
                start = int(row["sample"])
                window = samples[start:start + round(rate*.128)]
                row["candidate_instrument"] = closest(model, signal_features(rate, window, row["sample"]))
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    output.with_suffix(output.suffix + ".json").write_text(json.dumps({
        "input_sha256": sha256(args.input), "baseline_sha256": sha256(args.baseline),
        "candidate_sha256": sha256(args.model) if args.model else None,
        "bpm": args.bpm, "diagnostics": result.stderr.strip(),
        "note": "Unannotated detections only, not precision, recall or timing accuracy."
    }, indent=2) + "\n")
    print("Wrote diagnostics:", output)


if __name__ == "__main__":
    main()
