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
        """A pair has no majority to say which photo is off, so it is left alone."""
        result = T.sync_gallery({"a": room(0.6), "b": room(0.8)}, db_path=None)
        self.assertEqual({r.status for r in result.reports}, {"skipped"})
        self.assertIn("needs 3", result.reports[0].reason)
        self.assertEqual(result.corrected, {})

    def test_image_needing_more_than_the_cap_moves_exactly_the_cap(self):
        result = T.sync_gallery({"a": room(0.5), "b": room(0.55), "c": room(1.6)}, db_path=None)
        change, outlier = achieved(result, "c")
        self.assertGreater(abs(T.DEFAULT_STRENGTH * outlier.needed_dL), T.MAX_DL)   # really over the cap
        self.assertEqual(outlier.status, "corrected")
        self.assertIn("capped", outlier.reason)
        self.assertAlmostEqual(change, -T.MAX_DL, delta=0.3)
        self.assertIn("capped", T.short_note(outlier.status, outlier.reason, outlier.applied_dL))

    def test_applied_change_never_exceeds_the_caps(self):
        rng = np.random.default_rng(7)
        for trial in range(5):
            levels = rng.uniform(0.3, 1.8, size=4)
            casts = rng.uniform(-0.25, 0.25, size=(4, 3))
            images = {}
            for k, (level, cast) in enumerate(zip(levels, casts)):
                img = room(level, seed=k).astype(np.float32) / 255
                images[str(k)] = np.clip(img * (1 + cast), 0, 1)
            result = T.sync_gallery(images, db_path=None)
            for r in result.reports:
                with self.subTest(trial=trial, image=r.name):
                    self.assertEqual(r.status, "corrected")
                    self.assertLessEqual(abs(r.applied_dL), T.MAX_DL + 0.3)
                    self.assertLessEqual(np.hypot(r.applied_da, r.applied_db), T.MAX_DAB + 1e-9)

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


class ToneStepTests(unittest.TestCase):
    """The pipeline step works on files written by Process, one image in memory at a time."""

    def _shoot(self, folder, levels, group="interior"):
        import cv2
        items = []
        for k, level in enumerate(levels):
            out = Path(folder) / f"room{k}_fused.jpg"
            cv2.imwrite(str(out), room(level, seed=k), [cv2.IMWRITE_JPEG_QUALITY, 95])
            items.append({"name": out.stem, "out_path": out, "source_path": out, "group": group})
        return items

    def test_corrected_outputs_keep_untoned_copy_and_web_copy_is_refreshed(self):
        from processing import datashield
        with tempfile.TemporaryDirectory() as d:
            items = self._shoot(d, (0.55, 0.7, 0.85))
            before = {i["name"]: i["out_path"].read_bytes() for i in items}
            outcome = T.tone_step(items, web_export=True)
            for item in items:
                status, _reason, applied = outcome[item["name"]]
                if status == "corrected" and abs(applied) > 0.5:
                    self.assertEqual(T.untoned_path(item["out_path"]).read_bytes(), before[item["name"]])
                    self.assertNotEqual(item["out_path"].read_bytes(), before[item["name"]])
                    self.assertTrue(datashield.web_path(item["out_path"]).exists())
            self.assertEqual({s for s, _, _ in outcome.values()}, {"corrected"})

    def test_small_group_is_left_alone_and_stale_untoned_removed(self):
        with tempfile.TemporaryDirectory() as d:
            items = self._shoot(d, (0.55, 0.85), group="exterior")
            before = items[0]["out_path"].read_bytes()
            T.untoned_path(items[0]["out_path"]).parent.mkdir()
            T.untoned_path(items[0]["out_path"]).write_bytes(b"left over from an earlier run")
            outcome = T.tone_step(items)
            self.assertEqual(outcome[items[0]["name"]][0], "skipped")
            self.assertEqual(items[0]["out_path"].read_bytes(), before)
            self.assertFalse(T.untoned_path(items[0]["out_path"]).exists())

    def test_interiors_and_exteriors_are_matched_separately(self):
        with tempfile.TemporaryDirectory() as d:
            outside = Path(d) / "exteriors"      # own folder: file names repeat across groups
            outside.mkdir()
            interiors = self._shoot(d, (0.5, 0.52, 0.55), group="interior")
            exteriors = self._shoot(outside, (0.9, 0.92, 0.95), group="exterior")
            for item in exteriors:
                item["name"] = "ext_" + item["name"]
            outcome = T.tone_step(interiors + exteriors)
            # Within each group the images are close, so changes stay small (no pull toward the other group).
            self.assertTrue(all(abs(applied) < 2.0 for _, _, applied in outcome.values()))

    def test_colour_is_matched_too_in_the_whole_run_and_for_one_photo(self):
        """The app passes the measurements as a generator; the colour target used to come out empty."""
        import cv2
        with tempfile.TemporaryDirectory() as d:
            items = self._shoot(d, (0.7, 0.7, 0.7))
            yellow = room(0.7, seed=2).astype(np.float32) * (0.88, 1.0, 1.06)      # B, G, R: a warm cast
            cv2.imwrite(str(items[2]["out_path"]), np.clip(yellow, 0, 255).astype(np.uint8),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            before = [T.measure(cv2.imread(str(i["out_path"]))) for i in items]
            gap = before[2].b - before[0].b
            self.assertGreater(gap, 5)                          # there is a cast to correct
            _status, reason, _moved, alone = T.match_one({k: (i["out_path"], "interior")
                                                          for k, i in enumerate(items)}, 2)
            self.assertIsNone(reason)
            outcome = T.tone_step(items)
            together = cv2.imread(str(items[2]["out_path"]))
            for picture in (alone, together):                   # 70% of the way, like the brightness
                self.assertAlmostEqual(T.measure(picture).b - before[0].b, 0.3 * gap, delta=0.6)
            self.assertIsNone(outcome[items[2]["name"]][1])

    def test_target_is_the_same_from_a_list_and_a_generator(self):
        stats = [T.measure(room(level, seed=k)) for k, level in enumerate((0.55, 0.7, 0.85))]
        self.assertEqual(T.group_target(s for s in stats), T.group_target(stats))
        self.assertIsNotNone(T.group_target(s for s in stats)["a"])

    def test_row_notes(self):
        self.assertEqual(T.short_note("corrected", None, -2.34), "tone matched (-2.3 L)")
        self.assertEqual(T.short_note("corrected", "capped: needed dL=-23.0, moved -12", -12.0),
                         "tone matched partly (-12.0 L, capped)")
        self.assertEqual(T.short_note("skipped", "group 'exterior' has 2 images, needs 3", 0.0),
                         "tone kept (fewer than 3 photos)")


if __name__ == "__main__":
    unittest.main()
