"""Synthetic data here verifies plumbing only; it is never used for training a model."""
import csv
import json
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import eval_local_bank
import experiment


class ExperimentTests(unittest.TestCase):
    def test_partition_rejects_duplicate_cluster_across_groups(self):
        rows = [
            {"source_group": next(iter(experiment.VAL_GROUPS)), "cluster": "same", "sha256": "a"},
            {"source_group": next(iter(experiment.TEST_GROUPS)), "cluster": "same", "sha256": "b"},
        ]
        with self.assertRaisesRegex(ValueError, "crosses"):
            experiment.partition(rows)

    def test_augmentation_is_only_invoked_for_train(self):
        rows = [{"split": "train", "instrumento": label, "ruta_relativa": label,
                 "sha256": label, "source_group": label, "cluster": label}
                for label in ("bongo", "conga")]
        rows += [{"split": part, "instrumento": "bongo", "ruta_relativa": part,
                  "sha256": part, "source_group": part, "cluster": part} for part in ("val", "test")]
        accessed = []
        def fake_read(path):
            accessed.append(path)
            return 44100, [1.] * 20
        with patch.object(experiment, "resolve_audio", side_effect=lambda x: x), \
             patch.object(experiment, "read_wav", side_effect=fake_read), \
             patch.object(experiment, "augment", return_value=[[1.]]), \
             patch.object(experiment, "features", return_value=[1.]):
            model = experiment.fit(rows)
        self.assertEqual(accessed, ["bongo", "conga", "val"])
        self.assertIsNone(model["thresholds"]["conga"])
        self.assertEqual(experiment.prediction(model, [1.])[0], "unknown")

    def test_metrics_distinguish_zero_from_no_support(self):
        m = experiment.metrics(["shaker", "bass", "bass"], ["unknown", "conga", "unknown"])
        self.assertEqual(m["hats_shakers"]["false_hand_rate"], 0.)
        self.assertEqual(m["bass"], {"count": 2, "as_conga": 1, "as_unknown": 1})
        self.assertIsNone(m["per_class"]["bongo"]["recall"])
        self.assertEqual(experiment.threshold_observations(m)["shaker"], "below_target")
        self.assertEqual(experiment.threshold_observations(m)["bongo"], "not_evaluable_no_test_positives")

    def test_threshold_uses_validation_positives_and_negatives(self):
        rows = [{"split": part, "instrumento": label, "ruta_relativa": part + label,
                 "sha256": part + label, "source_group": part + label, "cluster": part + label}
                for part, label in (("train", "bongo"), ("train", "conga"),
                                    ("val", "bongo"), ("val", "agogo"))]
        with patch.object(experiment, "resolve_audio", side_effect=lambda x: x), \
             patch.object(experiment, "read_wav", return_value=(44100, [1.] * 20)), \
             patch.object(experiment, "augment", return_value=[[1.]]), \
             patch.object(experiment, "features", return_value=[1.]), \
             patch.object(experiment, "raw_prediction", side_effect=[("bongo", .9), ("bongo", .8)]):
            model = experiment.fit(rows)
        self.assertEqual(model["thresholds"]["bongo"], .9)
        with patch.object(experiment, "raw_prediction", return_value=("bongo", .89)):
            self.assertEqual(experiment.prediction(model, [1.])[0], "unknown")
        with patch.object(experiment, "raw_prediction", return_value=("bongo", .9)):
            self.assertEqual(experiment.prediction(model, [1.])[0], "bongo")

    def test_local_bank_reports_bass_and_rejects_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            wav = root / "example.wav"
            samples = [round(8000 * math.sin(2 * math.pi * 100 * i / 8000)) for i in range(1024)]
            with wave.open(str(wav), "wb") as stream:
                stream.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                stream.writeframes(struct.pack("<1024h", *samples))
            manifest = root / "bank.csv"
            with manifest.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["path", "label", "source_id", "verified"])
                writer.writeheader()
                writer.writerow(dict(path="example.wav", label="bass", source_id="local-session", verified="yes"))
            model = root / "model.json"
            model.write_text("{}")
            baseline = root / "baseline"
            baseline.write_text("test")
            args = SimpleNamespace(manifest=str(manifest), output=str(root / "output.json"),
                                   model=str(model), baseline=str(baseline))
            with patch.object(eval_local_bank, "baseline_thresholds", return_value=[]), \
                 patch.object(eval_local_bank, "baseline_window", return_value="conga"), \
                 patch.object(eval_local_bank, "prediction", return_value=("unknown", "conga", .4)), \
                 patch.object(eval_local_bank, "resolve_audio", return_value=wav):
                eval_local_bank.bank(args, {"calibration": {}}, [])
                result = json.loads((root / "output.json").read_text())
                self.assertEqual(result["baseline"]["bass"]["as_conga"], 1)
                self.assertEqual(result["candidate"]["bass"]["as_unknown"], 1)
                from common import sha256
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    eval_local_bank.bank(args, {}, [{"sha256": sha256(wav), "source_group": "elsewhere",
                                                   "ruta_relativa": "unused"}])
                val = root / "val.wav"
                with wave.open(str(val), "wb") as stream:
                    stream.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                    stream.writeframes(struct.pack("<1024h", *reversed(samples)))
                val_manifest = root / "val.csv"
                val_manifest.write_text("path,label,source_id,verified\nval.wav,bongo,local-session,yes\n")
                args.calibration_manifest = str(val_manifest)
                with self.assertRaisesRegex(ValueError, "crosses validation"):
                    eval_local_bank.bank(args, {"calibration": {}}, [])


if __name__ == "__main__":
    unittest.main()
