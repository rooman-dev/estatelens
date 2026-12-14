"""Focal length from EXIF for TrueVertical (core/prototype.py read_focal_35mm, focal_px)."""

import unittest
from types import SimpleNamespace
from unittest import mock

from core import prototype as P


class FocalPxTests(unittest.TestCase):
    def test_full_frame_lens_equal_to_sensor_width_gives_image_width(self):
        # 36 mm lens on a 36 x 24 mm sensor: focal length = sensor width, in any unit
        self.assertAlmostEqual(P.focal_px(36, 6000, 4000), 6000, delta=1)

    def test_phone_frame_4_3_and_its_16_9_crop_agree(self):
        """A 16:9 photo is cut from the 4:3 sensor keeping its long side: same lens, same pixels."""
        full = P.focal_px(24, 4032, 3024)
        self.assertAlmostEqual(full / 4032, 0.693, delta=0.002)
        self.assertAlmostEqual(P.focal_px(24, 4032, 2268), full, delta=1)
        self.assertAlmostEqual(P.focal_px(24, 2268, 4032), full, delta=1)       # portrait

    def test_half_size_halves_it(self):
        self.assertAlmostEqual(P.focal_px(24, 2016, 1512) * 2, P.focal_px(24, 4032, 3024), delta=1)

    def test_unknown_focal_gives_none(self):
        self.assertIsNone(P.focal_px(None, 4032, 3024))


class ReadFocalTests(unittest.TestCase):
    def read_with(self, tags):
        with mock.patch("builtins.open", mock.mock_open(read_data=b"")), \
                mock.patch.object(P.exifread, "process_file", return_value=tags):
            return P.read_focal_35mm("photo.dng")

    def test_reads_the_tag(self):
        self.assertEqual(self.read_with({"EXIF FocalLengthIn35mmFilm": SimpleNamespace(values=[24])}), 24.0)

    def test_missing_zero_or_absurd_values_are_none(self):
        self.assertIsNone(self.read_with({}))
        self.assertIsNone(self.read_with({"EXIF FocalLengthIn35mmFilm": SimpleNamespace(values=[0])}))
        self.assertIsNone(self.read_with({"EXIF FocalLengthIn35mmFilm": SimpleNamespace(values=[65535])}))


if __name__ == "__main__":
    unittest.main()
