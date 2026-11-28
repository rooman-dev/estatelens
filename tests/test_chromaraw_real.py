"""ChromaRaw (core/prototype.py) on real camera RAW files.

RAW photos are not committed (size, privacy), so these tests use the local test
folder when it exists and are reported as skipped elsewhere.
"""

import unittest
from pathlib import Path

import numpy as np

from core.prototype import brightness, exposure_order, find_frames, group_brackets, load_image

FOLDER = Path(r"D:\downloads on D\mobisystems-drive-download-2026-11-28_10_22_58+0000")


@unittest.skipUnless(FOLDER.is_dir(), "real RAW test folder not on this machine")
class RealRawTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = find_frames(FOLDER)
        cls.brackets, cls.warnings = group_brackets(cls.frames)

    def test_raw_preferred_over_matching_jpeg_and_all_brackets_found(self):
        self.assertEqual(len(self.frames), 55)                       # 55 RAW + 55 JPEG files on disk
        self.assertTrue(all(f["path"].suffix.upper() in {".ORF", ".SRW"} for f in self.frames))
        self.assertEqual(len(self.brackets), 16)
        self.assertEqual(sorted(len(b) for b in self.brackets), [3] * 12 + [4] + [5] * 3)

    def test_every_frame_has_the_exif_grouping_needs(self):
        for f in self.frames:
            with self.subTest(frame=f["path"].name):
                self.assertIsNotNone(f["timestamp"])
                self.assertIsNotNone(brightness(f))

    def test_raw_decodes_to_float_0_255_and_exposures_get_brighter(self):
        for camera_prefix in ("SAM_", "P607", "922"):              # three cameras: Samsung, two Olympus
            bracket = next(b for b in self.brackets if b[0]["path"].name.startswith(camera_prefix))
            bracket = sorted(bracket, key=exposure_order)
            with self.subTest(camera=camera_prefix):
                images = [load_image(f["path"], half_size=True) for f in bracket]
                self.assertEqual(len({im.shape for im in images}), 1)
                for im in images:
                    self.assertEqual(im.dtype, np.float32)
                    self.assertGreaterEqual(float(im.min()), 0.0)
                    self.assertLessEqual(float(im.max()), 255.0)
                means = [float(im.mean()) for im in images]
                self.assertEqual(means, sorted(means))              # dark to bright, as EXIF says


if __name__ == "__main__":
    unittest.main()
