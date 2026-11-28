"""EchoLearn (core/echolearn.py): learned slider defaults, checked against hand calculations."""

import tempfile
import unittest
from pathlib import Path

from core import echolearn as E


class EchoLearnTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.db = Path(self._dir.name) / "echo.db"

    def tearDown(self):
        self._dir.cleanup()

    def log(self, scene, param, value, times=1):
        for _ in range(times):
            E.log_adjustment(scene, param, E.GLOBAL_DEFAULTS[param], value, db_path=self.db)

    def test_global_defaults_until_min_samples(self):
        self.log("kitchen", "clahe_clip", 2.0, times=E.MIN_SAMPLES - 1)
        self.assertEqual(E.get_defaults("kitchen", db_path=self.db), E.GLOBAL_DEFAULTS)

    def test_plain_mean_once_enough_samples(self):
        self.log("kitchen", "clahe_clip", 2.0, times=E.MIN_SAMPLES)       # each delta +0.5
        self.assertAlmostEqual(E.get_defaults("kitchen", db_path=self.db)["clahe_clip"], 2.0)

    def test_recent_edits_weigh_more_after_many_samples(self):
        """Hand-computed: avg += max(1/k, MIN_ALPHA) * (delta_k - avg), oldest first."""
        deltas = [0.5] * 5 + [0.0] * 5
        self.log("kitchen", "clahe_clip", 2.0, times=5)
        self.log("kitchen", "clahe_clip", E.GLOBAL_DEFAULTS["clahe_clip"], times=5)
        avg = 0.0
        for k, delta in enumerate(deltas, 1):
            avg += max(1 / k, E.MIN_ALPHA) * (delta - avg)
        self.assertAlmostEqual(E.get_defaults("kitchen", db_path=self.db)["clahe_clip"],
                               E.GLOBAL_DEFAULTS["clahe_clip"] + avg)

    def test_scenes_and_params_are_independent(self):
        self.log("kitchen", "clahe_clip", 2.0, times=5)
        self.assertEqual(E.get_defaults("bathroom", db_path=self.db), E.GLOBAL_DEFAULTS)
        self.assertEqual(E.get_defaults("kitchen", db_path=self.db)["saturation"], E.GLOBAL_DEFAULTS["saturation"])

    def test_log_returns_delta_and_reset_deletes(self):
        self.assertAlmostEqual(E.log_adjustment("kitchen", "saturation", 1.1, 1.3, db_path=self.db), 0.2)
        self.log("bathroom", "saturation", 1.2, times=2)
        self.assertEqual(E.reset_profile("kitchen", db_path=self.db), 1)
        self.assertEqual(E.reset_profile(db_path=self.db), 2)


if __name__ == "__main__":
    unittest.main()
