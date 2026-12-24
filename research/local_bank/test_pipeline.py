"""Synthetic fixtures exercise pipeline mechanics only, not detector performance."""
import csv
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from unittest.mock import patch

import pipeline


def wav(path, frequency, frames=800, rate=8000):
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = [round(12000 * math.sin(2 * math.pi * frequency * i / rate)) if frequency else 0
               for i in range(frames)]
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(struct.pack("<" + "h"*len(samples), *samples))


def fake_baseline(path):
    path.write_text(f"""#!{sys.executable}
import struct, sys
if '--thresholds' in sys.argv:
    print(' '.join(['0.5'] * 15))
else:
    stream = sys.stdin.buffer
    while True:
        header = stream.read(4)
        if not header:
            break
        n = struct.unpack('<I', header)[0]
        data = stream.read(8*n)
        if len(data) != 8*n:
            sys.exit(3)
        scores = [0.] * 15
        scores[6] = .7
        sys.stdout.buffer.write(struct.pack('<15f', *scores))
        sys.stdout.buffer.flush()
""")
    path.chmod(0o755)


class PipelineTests(unittest.TestCase):
    def test_inventory_keeps_silent_long_unlabeled_and_unreadable(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            wav(root / "bongo" / "silent.wav", 0)
            wav(root / "loop" / "long.wav", 122, frames=24000)
            (root / "unknown.wav").write_bytes(b"not a wav")
            (root / "notes.txt").write_text("notes")
            rows = pipeline.inventory(root)
            self.assertEqual(len(rows), 4)
            entries = {row["relative_path"]: row for row in rows}
            self.assertEqual(entries["bongo/silent.wav"]["media_status"], "audio")
            self.assertEqual(entries["loop/long.wav"]["media_status"], "audio")
            self.assertGreater(float(entries["loop/long.wav"]["duration_seconds"]), 2)
            self.assertNotEqual(entries["unknown.wav"]["media_status"], "not_audio")
            self.assertTrue(all(row["sha256"] for row in rows))
            self.assertEqual(entries["bongo/silent.wav"]["inferred_label"], "bongo")

    def test_duplicate_and_source_groups_cannot_cross_splits(self):
        rows = [{"relative_path": name, "folder": folder, "sha256": sha}
                for name, folder, sha in (("a/1.wav", "a", "same"), ("b/2.wav", "b", "same"),
                                          ("c/3.wav", "c", "third"), ("d/4.wav", "d", "fourth"))]
        labels = {row["relative_path"]: {"source_id": "shared" if row["folder"] in ("c", "d") else row["folder"],
                                         "source_verified": "yes", "label_verified": "yes",
                                         "label_scope": "exclusive", "label": "bongo"} for row in rows}
        result = {row["relative_path"]: row for row in pipeline.group_split(rows, labels)}
        self.assertEqual(result["a/1.wav"]["group"], result["b/2.wav"]["group"])
        self.assertEqual(result["c/3.wav"]["group"], result["d/4.wav"]["group"])
        self.assertEqual(result["a/1.wav"]["split"], result["b/2.wav"]["split"])

    def test_near_duplicate_fingerprint_merges_sources(self):
        rows = [{"relative_path": name, "folder": name, "sha256": name} for name in ("a", "b", "c")]
        labels = {row["relative_path"]: {"source_id": row["relative_path"], "source_verified": "yes",
                                          "label_verified": "yes", "label_scope": "exclusive", "label": "bongo"}
                  for row in rows}
        signatures = {"a": [1., 0.], "b": [.999, .01], "c": [0., 1.]}
        result = {r["relative_path"]: r for r in pipeline.group_split(rows, labels, signatures)}
        self.assertEqual(result["a"]["group"], result["b"]["group"])
        self.assertNotEqual(result["a"]["group"], result["c"]["group"])

    def test_verified_mixed_labels_and_unknown_are_distinct(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "annotations.csv"
            rows = [{"relative_path": "loop.wav", "sha256": "abc", "media_status": "audio"}]
            annotation = {"relative_path": "loop.wav", "sha256": "abc", "source_id": "session",
                          "source_verified": "yes", "label": "bongo|tambourine",
                          "label_verified": "yes", "label_scope": "mixed"}
            pipeline.write_csv(path, pipeline.ANNOTATION_FIELDS, [annotation])
            self.assertEqual(pipeline.annotations(rows, path)["loop.wav"]["label"], "bongo|tambourine")
            annotation.update(label="unknown", label_scope="exclusive")
            pipeline.write_csv(path, pipeline.ANNOTATION_FIELDS, [annotation])
            with self.assertRaises(pipeline.PipelineError):
                pipeline.annotations(rows, path)

    def test_extract_includes_whole_loop_and_silence(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            wav(p / "silence.wav", 0, frames=9000)
            wav(p / "loop.wav", 200, frames=9000)
            class Baseline:
                thresholds = [1.] * 15
                def scores(self, samples):
                    return [0.] * 15
            silent, _, silent_blocks, silent_signature = pipeline.extract(p / "silence.wav", pipeline.digest(p / "silence.wav"), Baseline())
            audio, _, audio_blocks, _ = pipeline.extract(p / "loop.wav", pipeline.digest(p / "loop.wav"), Baseline())
            self.assertGreaterEqual(audio_blocks, 4)
            self.assertEqual(audio_blocks, silent_blocks)
            self.assertNotEqual(audio, silent)
            self.assertIsNone(silent_signature)

    def test_truncated_wav_fails_instead_of_skipping_samples(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "truncated.wav"
            wav(path, 200)
            path.write_bytes(path.read_bytes()[:-20])
            with patch.object(pipeline.shutil, "which", return_value=None):
                with self.assertRaisesRegex(pipeline.PipelineError, "Truncated"):
                    list(pipeline.pcm_blocks(path))

    def test_end_to_end_and_unverified_held_out_of_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            bank, output = root / "bank", root / "out"
            for class_index, label in enumerate(("bongo", "conga")):
                for group in range(3):
                    wav(bank / f"{label}_{group}" / "sample.wav", 130 + class_index*140 + group*17)
            wav(bank / "unknown" / "unlabeled.wav", 0, frames=2500)
            wav(bank / "mixed" / "wet-loop.wav", 600, frames=3500)
            binary = root / "baseline"
            fake_baseline(binary)
            command = [sys.executable, str(Path(pipeline.__file__)), "--bank-dir", str(bank),
                       "--output-dir", str(output)]
            subprocess.run(command, check=True, capture_output=True, text=True)
            self.assertEqual(json.loads((output / "metrics.json").read_text())["status"], "awaiting_annotations")
            template = output / "annotations-template.csv"
            rows = pipeline.read_csv(template)
            for row in rows:
                folder = Path(row["relative_path"]).parent.name
                if folder.startswith(("bongo_", "conga_")):
                    row.update(source_id=folder, source_verified="yes", label=folder.split("_")[0],
                               label_verified="yes", label_scope="exclusive")
                elif folder == "mixed":
                    row.update(source_id=folder, source_verified="yes", label="bongo|conga",
                               label_verified="yes", label_scope="mixed")
            pipeline.write_csv(template, pipeline.ANNOTATION_FIELDS, rows)
            subprocess.run(command + ["--annotations", str(template), "--baseline", str(binary)],
                           check=True, capture_output=True, text=True)
            result = json.loads((output / "metrics.json").read_text())
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["processed_audio"], 8)
            self.assertEqual(result["verified"]["val"], 2)
            self.assertEqual(result["verified"]["test"], 2)
            self.assertEqual(result["unverified_or_mixed"], 2)
            splits = pipeline.read_csv(output / "splits.csv")
            unknown = [row for row in splits if row["relative_path"].endswith("unlabeled.wav")]
            model = json.loads((output / "model.json").read_text())
            self.assertFalse(set(row["sha256"] for row in unknown) & set(model["train_sha256"]))
            consistency = pipeline.read_csv(output / "consistency.csv")
            self.assertEqual(len(consistency), 2)
            self.assertGreater(max(int(r["blocks"]) for r in consistency), 1)
            mixed = next(row for row in splits if row["relative_path"].endswith("wet-loop.wav"))
            if mixed["split"] == "train":
                record = next(r for r in model["train_positive_labels"] if r["sha256"] == mixed["sha256"])
                self.assertEqual(record["labels"], ["bongo", "conga"])

    def test_failure_overwrites_previous_success_status(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            wav(root / "bank" / "sample.wav", 300)
            output = root / "out"
            command = [sys.executable, str(Path(pipeline.__file__)), "--bank-dir", str(root / "bank"),
                       "--output-dir", str(output)]
            subprocess.run(command, check=True, capture_output=True, text=True)
            (output / "metrics.json").write_text('{"status":"completed"}')
            failure = subprocess.run(command + ["--annotations", str(output / "missing.csv")],
                                     capture_output=True, text=True)
            self.assertNotEqual(failure.returncode, 0)
            self.assertEqual(json.loads((output / "metrics.json").read_text())["status"], "failed")

    def test_refuses_to_overwrite_tracked_research_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            wav(Path(d) / "sample.wav", 300)
            tracked = pipeline.ROOT / "metrics.json"
            before = tracked.read_bytes()
            result = subprocess.run([sys.executable, str(Path(pipeline.__file__)), "--bank-dir", d,
                                     "--output-dir", str(pipeline.ROOT)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(tracked.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
