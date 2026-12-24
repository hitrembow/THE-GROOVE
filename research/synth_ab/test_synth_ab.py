import json
import tempfile
import unittest
from pathlib import Path

import ab_experiment as ab
import generate_synth_perc as gen
from common import read_wav


def fake_rows():
    rows = []
    layout = {"conga": ["Conga", "Quinto", "Tumba"], "bongo": ["BongoH", "BongoL"], "cabasa": ["Cabasa1"]}
    for label, devices in layout.items():
        for d in devices:
            for i in range(2):
                rows.append({"label": label, "device": f"{label}::{d}", "sha256": f"{label}{d}{i}"})
    return rows


class SyntheticTruth(unittest.TestCase):
    def test_onset_and_roles_are_exact_and_deterministic(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            rows = gen.generate_train(a, 1, 5)
            again = gen.generate_train(b, 1, 5)
            self.assertEqual(rows, again)
            for r in rows:
                self.assertEqual(r["role"], "train_only")
                rate, x = read_wav(Path(a) / r["file"])
                onset = r["onset_sample"]
                self.assertLess(max(map(abs, x[:onset])), 2e-2)  # only the noise floor precedes the onset
                self.assertGreater(max(map(abs, x[onset:onset + 441])), 4e-2)
                self.assertGreater(r["duration_ms"], 0)

    def test_loop_has_separated_ghosts_overlaps_and_truth(self):
        with tempfile.TemporaryDirectory() as d:
            gen.generate_loop(d, "l", 3, 110, bars=1)
            truth = ab.read_csv(Path(d) / "l.truth.csv")
            roles = {r["role"] for r in truth}
            self.assertTrue({"main", "overlap_main", "overlap_layer", "flam_ghost"} <= roles)
            mains = [float(r["amplitude"]) for r in truth if r["role"] == "main"]
            ghosts = [float(r["amplitude"]) for r in truth if r["role"] == "flam_ghost"]
            self.assertLess(max(ghosts), min(mains) / 3)
            _, x = read_wav(Path(d) / "l.wav")
            self.assertTrue(all(0 <= int(r["onset_sample"]) < len(x) for r in truth))


class NoLeakage(unittest.TestCase):
    def test_devices_never_cross_and_every_round_has_a_test_device(self):
        rows = fake_rows()
        for round_index in range(ab.ROUNDS):
            fold = ab.assign(rows, round_index)
            ab.check_no_leak(fold)
            owners = {}
            for r in fold:
                owners.setdefault(r["device"], set()).add(r["split"])
            self.assertTrue(all(len(v) == 1 for v in owners.values()))
            self.assertTrue(any(r["split"] == "test" for r in fold))
        self.assertEqual({r["split"] for r in ab.assign(rows, 0) if r["label"] == "cabasa"}, {"train"})

    def test_synthetic_audio_rejected_outside_train(self):
        rows = [dict(r, split="train") for r in fake_rows()]
        rows[0]["split"], rows[0]["synthetic"] = "val", True
        with self.assertRaises(ValueError):
            ab.check_no_leak(rows)

    def test_synthetic_share_matches_requested_proportion(self):
        pool = {c: [(f"{c}{i}", [0.]) for i in range(60)] for c in ab.SYNTH_CLASSES}
        chosen = ab.pick_synthetic(pool, set(ab.SYNTH_CLASSES) | {"cabasa"}, 300, .25, 1)
        self.assertEqual(len(chosen), 100)
        self.assertNotIn("cabasa", {label for label, _ in chosen})
        self.assertAlmostEqual(len(chosen) / (len(chosen) + 300), .25)


class Scoring(unittest.TestCase):
    def test_match_is_one_to_one_and_signed(self):
        truth = [{"onset_sample": 1000}, {"onset_sample": 1100}]
        matched, extra = ab.match(truth, [1044, 5000], 44100, 25)
        self.assertEqual([(i, j) for i, _, j in matched], [(0, 0)])
        self.assertAlmostEqual(matched[0][1], 44 * 1000 / 44100)
        self.assertEqual(extra, 1)

    def test_verdict_discards_unproven_or_worse_b(self):
        base = {"core_classes": {"macro_f1": .6, "hat_shaker_false_positive_rate": .05, "abstention_rate": .1}}

        def run(low, f1=.9, fp=.05, abstain=.1):
            summary = {"core_classes": {"macro_f1": f1, "hat_shaker_false_positive_rate": fp,
                                        "abstention_rate": abstain}}
            return {"summary": summary, "uncalibrated_nearest_summary": summary,
                    "bootstrap_core_macro_f1_B_minus_A": {"ci95": [low, .4]},
                    "bootstrap_uncalibrated_core_macro_f1_B_minus_A": {"ci95": [low, .4]}}
        self.assertTrue(ab.verdict(base, base, [run(.05)])["recommend_B"])
        self.assertFalse(ab.verdict(base, base, [run(-.01)])["recommend_B"])  # CI includes zero
        self.assertFalse(ab.verdict(base, base, [run(.05, f1=.7)])["recommend_B"])  # below 80%
        self.assertFalse(ab.verdict(base, base, [run(.05, fp=.2)])["recommend_B"])  # more hat FPs


if __name__ == "__main__":
    unittest.main()
