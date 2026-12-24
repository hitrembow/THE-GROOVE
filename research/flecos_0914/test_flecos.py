import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ghost_overlap_diag import pair  # noqa: E402
from local_threshold_sweep import recovered  # noqa: E402
import generate_lows  # noqa: E402


class FlecosTests(unittest.TestCase):
    def test_pairing_is_one_to_one_and_counts_extras(self):
        truth = [{"sample": 1000}, {"sample": 1100}]
        paired, extra = pair(truth, [{"sample": 1050}, {"sample": 9000}], 100)
        self.assertEqual(len(paired), 1)
        self.assertEqual(extra, 1)

    def test_recovered_respects_factor_and_min_separation(self):
        rejected = [{"reason": "local", "sample": 5000, "ratio": .92, "needed": 1.},
                    {"reason": "local", "sample": 5100, "ratio": .95, "needed": 1.},
                    {"reason": "global", "sample": 9000, "ratio": .99, "needed": 1.}]
        self.assertEqual(recovered(rejected, .9, [], 500), [5000])
        self.assertEqual(recovered(rejected, .9, [4900], 500), [])
        self.assertEqual(recovered(rejected, 1.0, [], 10), [])

    def test_lows_are_deterministic_and_have_pre_roll(self):
        first = generate_lows.note(110, [1, .5], 0, 4)
        self.assertEqual(first, generate_lows.note(110, [1, .5], 0, 4))
        self.assertTrue(all(v == 0 for v in first[:4410]))


if __name__ == "__main__":
    unittest.main()
