"""Small copies after each step: kept for the window only, and never able to change or stop a run."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from core.prototype import fuse_to_image  # noqa: E402
from core.scheduler import frame_from_path, fuse_tiled_to_image  # noqa: E402
from processing.single_image import prepare_single  # noqa: E402
from ui import main_window as M  # noqa: E402
from ui.step_previews import KEEP, StepPreviews, keep_preview  # noqa: E402

app = QApplication.instance() or QApplication([])


def flat(value, w=60, h=40):
    return np.full((h, w, 3), value, np.uint8)


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.store = StepPreviews()
        self.addCleanup(self.store.close)

    def test_copies_are_at_most_1200_px(self):
        self.store.put(0, "merge", flat(90, 3000, 1500))
        image = self.store.get(0, "merge")
        self.assertEqual((image.width(), image.height()), (1200, 600))
        self.assertIsNone(self.store.get(0, "sky"))

    def test_ten_photos_stay_in_memory_and_older_ones_come_back_from_disk(self):
        for photo in range(KEEP + 3):
            self.store.put(photo, "merge", flat(10 * photo))
        self.assertEqual(KEEP, 10)
        self.assertEqual(sorted(self.store._memory), list(range(3, KEEP + 3)))
        self.assertAlmostEqual(self.store.get(1, "merge").pixelColor(5, 5).red(), 10, delta=1)
        self.assertEqual(len(self.store._memory), KEEP)

    def test_drop_and_close_delete_the_files(self):
        folder = Path(self.store._folder.name)
        for step in ("merge", "sky"):
            self.store.put(0, step, flat(5))
        self.store.drop(0, "sky")
        self.assertEqual((self.store.has(0, "merge"), self.store.has(0, "sky")), (True, False))
        self.store.close()
        self.assertFalse(folder.exists())

    def test_a_full_disk_is_not_an_error(self):
        with mock.patch.object(Path, "write_bytes", side_effect=OSError("disk full")):
            self.assertFalse(keep_preview(self.store, 0, "merge", flat(5)))
        self.assertIsNone(self.store.get(0, "merge"))


class CallbackTests(unittest.TestCase):
    """With and without the preview callback, the three fusion paths give the same pixels.

    On one OpenCV thread: its parallel merge adds floats in a varying order, so even two
    identical runs can differ by one level in a few pixels.
    """

    def setUp(self):
        self.addCleanup(cv2.setNumThreads, cv2.getNumThreads())
        cv2.setNumThreads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        rng = np.random.default_rng(1)
        base = cv2.resize(rng.integers(0, 255, (30, 40, 3), np.uint8), (640, 480), interpolation=cv2.INTER_CUBIC)
        for n, gain in enumerate((0.5, 1.0, 1.5)):
            cv2.imwrite(str(self.dir / f"{n}.png"), np.clip(base * gain, 0, 255).astype(np.uint8))
            cv2.imwrite(str(self.dir / f"{n}.jpg"), np.clip(base * gain, 0, 255).astype(np.uint8))
        self.bracket = [frame_from_path(self.dir / f"{n}.jpg") for n in range(3)]

    def check(self, run, first):
        seen = []
        plain = run(None)
        watched = run(lambda step, image: seen.append((step, image.shape)))
        self.assertTrue(np.array_equal(plain, watched))
        self.assertEqual(seen[0][0], first)

    def test_whole_image(self):
        self.check(lambda cb: fuse_to_image(self.bracket, False, False, preview=cb)[0], "merge")

    def test_tiled(self):
        self.check(lambda cb: fuse_tiled_to_image(self.bracket, False, False, 256, 64, preview=cb)[0], "merge")

    def test_single_photo(self):
        self.check(lambda cb: prepare_single(self.dir / "1.jpg", False, preview=cb)[0], "read")

    def test_worker_writes_the_same_file_with_and_without_previews(self):
        store = StepPreviews()
        self.addCleanup(store.close)
        files = []
        for name, previews in (("a", None), ("b", store)):
            out = self.dir / name
            with (mock.patch.object(M, "classify_scene", return_value=("other", 1.0)),
                  mock.patch.object(M, "is_exterior", return_value=(False, 1.0)),
                  mock.patch.object(M.aeroswap, "sky_step",
                                    return_value=SimpleNamespace(applied=False, reason="interior"))):
                worker = M.FuseWorker([self.bracket], out, M.FuseSettings(False, False, False), 1.5, 1.1,
                                      track=False, previews=previews)
                worker.run()
            self.assertEqual((worker.processed, worker.failed), (1, 0))
            files.append({p.relative_to(out): p.read_bytes() for p in out.rglob("*.jpg")})
        self.assertTrue(files[0])
        self.assertEqual(files[0], files[1])
        self.assertTrue(all(store.has(0, step) for step in ("merge", "enhance", "web")))
        self.assertFalse(store.has(0, "sky") or store.has(0, "straighten"))     # those changed nothing


class SavedPreviewsTest(unittest.TestCase):
    """The before and after pictures of a finished photo are there again when its shoot is reopened."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name) / "photo_fused.jpg"
        self.output.write_bytes(b"finished")
        patcher = mock.patch("core.scheduler.DEFAULT_DB", Path(folder.name) / "test.db")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.steps = {"merge": {"status": "done", "note": "3 exposures merged", "t0": 5.0, "secs": 2.0}}
        first = StepPreviews()
        first.put(0, "merge", np.full((40, 60, 3), 120, np.uint8))
        first.save(0, self.output, self.steps)
        first.close()

    def test_back_after_closing(self):
        again = StepPreviews()
        self.addCleanup(again.close)
        self.assertEqual(again.load(3, self.output)["merge"]["note"], "3 exposures merged")
        self.assertIsNotNone(again.get(3, "merge"))
        again.save(3, self.output, self.steps)              # saved again from the place it was read from
        self.assertIsNotNone(StepPreviews().load(0, self.output))
        again.clear()                                       # a new scan forgets them, but keeps them on disk
        self.assertIsNotNone(again.load(3, self.output))

    def test_not_used_for_another_finished_file(self):
        self.output.write_bytes(b"made again elsewhere")
        store = StepPreviews()
        self.addCleanup(store.close)
        self.assertIsNone(store.load(0, self.output))
        self.assertIsNone(store.get(0, "merge"))

if __name__ == "__main__":
    unittest.main()
