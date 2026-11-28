"""Perspective correction (TrueVertical, core/truevertical.py): known tilt in, known correction out.

The keystoned inputs are made with the same camera model the module assumes
(H = K R K^-1, focal length DEFAULT_FOCAL_FRAC x long side). So these tests check
the geometry and the safety rules, not robustness to a wrong focal-length guess
or to real clutter. That remains untested.
"""

import math
import unittest

import cv2
import numpy as np

from core import truevertical as tv


def pillars(width=1600, height=1200):
    """Light background with dark vertical bars, like door frames or wall edges."""
    img = np.full((height, width, 3), 200, np.uint8)
    for x in range(80, width - 60, 110):
        cv2.rectangle(img, (x, 60), (x + 40, height - 60), (40, 40, 40), -1)
    return img


def tilt(img, pitch_deg):
    """Simulate pointing the camera up/down by pitch_deg."""
    h, w = img.shape[:2]
    f = tv.DEFAULT_FOCAL_FRAC * max(h, w)
    k = np.diag([f, f, 1.0])
    rotation, _ = cv2.Rodrigues(np.array([math.radians(pitch_deg), 0.0, 0.0]))
    homography = tv._translation(w / 2, h / 2) @ k @ rotation @ np.linalg.inv(k) @ tv._translation(-w / 2, -h / 2)
    return cv2.warpPerspective(img, homography, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(200, 200, 200))


class SingleThreaded(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._threads = cv2.getNumThreads()
        cv2.setNumThreads(1)

    @classmethod
    def tearDownClass(cls):
        cv2.setNumThreads(cls._threads)


class KnownTiltTests(SingleThreaded):
    def test_known_pitch_is_recovered_and_lines_end_vertical(self):
        """Measured error was <= 0.002 deg; 0.1 deg is the module's own MIN_CORRECTION_DEG."""
        for pitch in (3, 5, 8, -6):
            with self.subTest(pitch=pitch):
                image = tilt(pillars(), pitch)
                before = tv.measure_verticality(image)[0]
                out, diag = tv.correct_perspective_with_diagnostics(image)
                self.assertTrue(diag["applied"], diag["reason"])
                self.assertAlmostEqual(diag["correction_deg"], abs(pitch), delta=0.1)
                self.assertGreater(before, 1.0)  # the input really was tilted
                self.assertLessEqual(diag["residual_deg"], 0.1)

    def test_output_keeps_aspect_ratio_and_minimum_area(self):
        image = tilt(pillars(), 8)
        out, diag = tv.correct_perspective_with_diagnostics(image)
        h, w = image.shape[:2]
        oh, ow = out.shape[:2]
        self.assertEqual((ow, oh), diag["output_size"])
        self.assertLess(ow, w)
        self.assertAlmostEqual(ow / oh, w / h, delta=0.01)
        self.assertGreaterEqual(diag["crop_area_frac"], tv.MIN_CROP_FRAC)


class DeclineTests(SingleThreaded):
    def test_already_vertical_image_is_returned_unchanged(self):
        image = pillars(1200, 900)
        out, diag = tv.correct_perspective_with_diagnostics(image)
        self.assertFalse(diag["applied"])
        self.assertEqual(diag["reason"], "already vertical")
        self.assertTrue(np.array_equal(out, image))

    def test_featureless_image_is_declined_unchanged(self):
        image = np.full((900, 1200, 3), 128, np.uint8)
        out, diag = tv.correct_perspective_with_diagnostics(image)
        self.assertFalse(diag["applied"])
        self.assertEqual(diag["reason"], "too few near-vertical lines (0)")
        self.assertTrue(np.array_equal(out, image))

    def test_tilt_beyond_max_correction_is_declined(self):
        image = tilt(pillars(), 35)
        out, diag = tv.correct_perspective_with_diagnostics(image)
        self.assertFalse(diag["applied"])
        self.assertTrue(diag["reason"].startswith("correction too large"), diag["reason"])
        self.assertGreater(diag["correction_deg"], tv.MAX_CORRECTION_DEG)
        self.assertTrue(np.array_equal(out, image))


if __name__ == "__main__":
    unittest.main()
