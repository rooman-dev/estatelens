"""A JPEG that is named like a RAW (IMG_1.DNG) is used as the JPEG it is."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from core.image_io import file_type
from core.memory_guard import frame_megapixels
from core.prototype import damage, find_frames, is_jpeg_only, load_image
from processing import quality_gate, window_sky
from processing.single_image import prepare_single


class MisnamedRawTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        picture = np.random.default_rng(1).integers(0, 255, (60, 80, 3), np.uint8)
        self.data = cv2.imencode(".jpg", cv2.resize(picture, (320, 240)))[1].tobytes()

    def write(self, name, data=None):
        path = self.folder / name
        path.write_bytes(self.data if data is None else data)
        return path

    def test_the_first_bytes_decide(self):
        self.assertEqual(file_type(self.write("a.DNG")), ".jpg")
        self.assertEqual(file_type(self.write("b.dng", b"MM\0*" + b"\0" * 40)), ".dng")
        self.assertEqual(file_type(self.write("c.JPG")), ".jpg")
        self.assertEqual(file_type(self.write("d.tif")), ".tif")
        self.assertEqual(file_type(self.folder / "missing.nef"), ".nef")

    def test_it_is_read_like_the_same_file_named_jpg(self):
        dng, jpg = self.write("a.DNG"), self.write("b.jpg")
        self.assertIsNone(damage(dng))
        np.testing.assert_array_equal(load_image(dng, False), load_image(jpg, False))
        self.assertEqual(frame_megapixels(dng, False), frame_megapixels(jpg, False))
        self.assertEqual(quality_gate._inspect(dng), quality_gate._inspect(jpg))
        np.testing.assert_array_equal(prepare_single(dng, False, False)[0], prepare_single(jpg, False, False)[0])

    def test_the_window_can_show_it(self):
        from ui import main_window as window
        dng = self.write("a.DNG")
        self.assertEqual(window.raw_size(dng), (320, 240))
        self.assertEqual(window.load_before_image(dng)[1], (320, 240))
        self.assertFalse(window.load_thumbnail(dng).isNull())
        self.assertEqual(window.fit_preview(dng)[1], (320, 240))

    def test_the_folder_scan_keeps_it_and_says_it_is_no_raw(self):
        for name in ("a.DNG", "b.DNG", "c.DNG"):
            self.write(name)
        frames = find_frames(self.folder)
        self.assertEqual([f["damage"] for f in frames], [None] * 3)
        self.assertTrue(is_jpeg_only(frames))
        for n, frame in enumerate(frames, 1):
            frame.update(exposure=n / 100, f_number=2.0, iso=100.0)
        self.assertIsNone(window_sky.darkest_exposure(frames))

    def test_a_cut_off_one_and_a_broken_raw_are_still_left_out(self):
        self.assertEqual(damage(self.write("a.DNG", self.data[:len(self.data) // 2])), "is cut off")
        self.assertEqual(damage(self.write("b.DNG", b"MM\0*" + b"\0" * 400)), "can't be read")


if __name__ == "__main__":
    unittest.main()
