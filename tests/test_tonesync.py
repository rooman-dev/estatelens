"""ToneSync (processing/tonesync.py): shared look across a shoot, with honest logging."""

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

from processing import tonesync as T


def room(level, seed=0, dtype=np.uint8):
    """Dark-room-like BGR image: a near-black shadow block plus a lit gradient scaled by `level`.

    The shadow block is what broke the old logging: darkening pushes it out of the
    pixels ToneSync measures, which moves the measured median.
    """
    rng = np.random.default_rng(seed)
    h, w = 300, 400
    L = np.tile(np.linspace(0.15, 0.75, w, dtype=np.float32), (h, 1)) * level
    L[:, : w // 4] = 0.02
    img = np.clip(np.dstack([L * 0.95, L, L * 1.05]) + rng.normal(0, 0.004, (h, w, 3)), 0, 1)
    if dtype == np.uint16:
        return (img * 65535).astype(np.uint16)
    return (img * 255).astype(np.uint8)


def achieved(result, name):
    report = next(r for r in result.reports if r.name == name)
    return T.measure(result.corrected[name]).L - report.stats.L, report


class SyncTests(unittest.TestCase):
    def test_correction_lands_where_it_was_aimed_and_is_logged_truthfully(self):
        """Measured on dark rooms: the old code logged +5.95 but achieved +5.38."""
        result = T.sync_gallery({"dark": room(0.55), "mid": room(0.7), "bright": room(0.85)}, db_path=None)
        for name in ("dark", "bright"):
            with self.subTest(image=name):
                change, report = achieved(result, name)
                wanted = T.DEFAULT_STRENGTH * report.needed_dL
                self.assertAlmostEqual(change, wanted, delta=0.3)
                self.assertAlmostEqual(report.applied_dL, change, delta=0.05)

    def test_identical_images_are_left_as_they_are(self):
        result = T.sync_gallery({n: room(0.7) for n in "abc"}, db_path=None)
        for name in "abc":
            change, report = achieved(result, name)
            self.assertEqual(report.status, "corrected")
            self.assertAlmostEqual(change, 0.0, delta=0.05)

    def test_small_group_is_skipped_with_reason(self):
        result = T.sync_gallery({"a": room(0.6), "b": room(0.8)}, db_path=None)
        self.assertEqual({r.status for r in result.reports}, {"skipped"})
        self.assertIn("needs 3", result.reports[0].reason)

    def test_image_needing_more_than_the_cap_is_skipped(self):
        result = T.sync_gallery({"a": room(0.5), "b": room(0.55), "c": room(1.6)}, db_path=None)
        outlier = next(r for r in result.reports if r.name == "c")
        self.assertEqual(outlier.status, "skipped")
        self.assertIn("needs dL=", outlier.reason)

    def test_groups_get_separate_targets(self):
        images = {"i1": room(0.5), "i2": room(0.52), "i3": room(0.55),
                  "e1": room(0.9), "e2": room(0.92), "e3": room(0.95)}
        groups = {n: ("interior" if n.startswith("i") else "exterior") for n in images}
        result = T.sync_gallery(images, groups=groups, db_path=None)
        self.assertLess(result.targets["interior"]["L"], result.targets["exterior"]["L"])
        self.assertTrue(all(r.status == "corrected" for r in result.reports))

    def test_dtype_is_preserved(self):
        result = T.sync_gallery({n: room(lv, dtype=np.uint16) for n, lv in (("a", 0.6), ("b", 0.7), ("c", 0.8))},
                                db_path=None)
        self.assertTrue(all(img.dtype == np.uint16 for img in result.corrected.values()))

    def test_one_run_row_and_one_row_per_image_logged(self):
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "tone.db"
            T.sync_gallery({"a": room(0.6), "b": room(0.7), "c": room(0.8)}, db_path=db)
            with closing(sqlite3.connect(db)) as conn:
                runs = conn.execute("SELECT COUNT(*) FROM tone_sync_runs").fetchone()[0]
                rows = conn.execute("SELECT COUNT(*) FROM tone_sync_images").fetchone()[0]
        self.assertEqual((runs, rows), (1, 3))


if __name__ == "__main__":
    unittest.main()
