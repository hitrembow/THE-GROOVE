"""Offline tests; synthetic samples here test plumbing, not model training."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import classify
import prepare
import timing


class PipelineTests(unittest.TestCase):
    def test_license_audit_fails_closed(self):
        tree = {"sha": prepare.REVISION, "truncated": False, "tree": [
            {"type": "blob", "path": "LICENSE", "sha": prepare.LICENSE_BLOB},
            {"type": "blob", "path": "README.md", "sha": prepare.README_BLOB},
            {"type": "blob", "path": "Membranophones/Struck Membranophones/Bongos/a.wav"},
        ]}
        self.assertEqual(len(prepare.audit_tree(tree)), 1)
        tree["tree"].append({"type": "blob", "path": "somewhere/LICENSE.txt", "sha": "x"})
        with self.assertRaises(ValueError):
            prepare.audit_tree(tree)
        tree["tree"].pop()
        tree["truncated"] = True
        with self.assertRaises(ValueError):
            prepare.audit_tree(tree)

    def test_split_rejects_source_leakage(self):
        paths = ["Membranophones/Struck Membranophones/Bongos/a.wav",
                 "Membranophones/Struck Membranophones/Bongos/b.wav"]
        manifest = [{"ruta_relativa": p, "instrumento": "bongo", "licencia": "CC0-1.0",
                     "procedencia": f"{classify.REPO}/tree/{classify.REVISION}", "sha256": p}
                    for p in paths]
        rows = [dict(r, source_group="Membranophones/Struck Membranophones/Bongos",
                     cluster=p, split=part) for r, p, part in zip(manifest, paths, ("train", "test"))]
        with patch.object(classify, "read_csv", side_effect=[rows, manifest]), \
             patch.object(classify, "resolve_audio", side_effect=lambda p: p), \
             patch.object(classify, "sha256", side_effect=lambda p: p):
            with self.assertRaisesRegex(ValueError, "crosses partitions"):
                classify.load_split("unused")

    def test_duplicate_clusters_remain_together(self):
        folders = list(prepare.FOLDERS)[:4]
        rows = [{"ruta_relativa": f"{folder}/sample.wav",
                 "instrumento": prepare.FOLDERS[folder], "licencia": "CC0-1.0",
                 "procedencia": f"{prepare.REPO}/tree/{prepare.REVISION}",
                 "sha256": "same" if i < 2 else str(i)}
                for i, folder in enumerate(folders)]
        captured = []
        with patch.object(prepare, "read_csv", return_value=rows), \
             patch.object(prepare, "resolve_audio", side_effect=lambda p: p), \
             patch.object(prepare, "sha256", side_effect=lambda p: rows[[r["ruta_relativa"] for r in rows].index(p)]["sha256"]), \
             patch.object(prepare, "fingerprint", return_value=[]), \
             patch.object(prepare, "write_csv", side_effect=lambda path, fields, result: captured.extend(result)):
            prepare.split("unused", "unused")
        same = [r for r in captured if r["sha256"] == "same"]
        self.assertEqual(len({r["split"] for r in same}), 1)
        self.assertEqual(len({r["cluster"] for r in same}), 1)

    def test_metrics_and_ghost_matching(self):
        result = classify.metrics(["bongo", "bongo", "shaker"], ["bongo", "shaker", "bongo"])
        self.assertEqual(result["per_class"]["bongo"]["precision"], .5)
        self.assertEqual(result["per_class"]["bongo"]["recall"], .5)
        truth = [{"onset_frame": "4410", "ghost": "0"}, {"onset_frame": "8820", "ghost": "1"}]
        timing_result = timing.measure(truth, [4410, 8864])
        self.assertEqual(timing_result["ghost_recall"], 1.)
        self.assertLess(timing_result["median_absolute_error_ms"], 1.)
        self.assertIsNone(timing.measure(truth, [])["median_absolute_error_ms"])

    def test_no_candidate_model_type_confusion(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.json"
            path.write_text(json.dumps({"type": "unexpected"}))
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                classify.evaluate([], path, "unused", "unused")

    def test_evaluation_rejects_stale_training_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.json"
            path.write_text(json.dumps({"type": "nearest_centroid_v1", "train_sha256": ["stale"],
                                        "train_source_groups": [], "train_clusters": [], "classes": {}}))
            with self.assertRaisesRegex(ValueError, "provenance"):
                classify.evaluate([], path, "unused", "unused")


if __name__ == "__main__":
    unittest.main()
