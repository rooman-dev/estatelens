"""Perspective correction (TrueVertical, core/truevertical.py): known tilt in, known correction out.

The keystoned inputs are made with the same camera model the module assumes
(H = K R K^-1, focal length DEFAULT_FOCAL_FRAC x long side unless a test says otherwise).
So these tests check the geometry and the safety rules, not robustness to real clutter.
FocalLengthTests checks what a wrong focal-length guess does and that the real one fixes it.
"""

import math
import unittest
from unittest import mock

import cv2
import numpy as np

from core import truevertical as tv


def pillars(width=1600, height=1200):
    """Light background with dark vertical bars, like door frames or wall edges."""
    img = np.full((height, width, 3), 200, np.uint8)
    for x in range(80, width - 60, 110):
        cv2.rectangle(img, (x, 60), (x + 40, height - 60), (40, 40, 40), -1)
    return img


def tilt(img, pitch_deg, focal_frac=None):
    """Simulate pointing the camera up/down by pitch_deg (lens: focal_frac x long side)."""
    h, w = img.shape[:2]
    f = (focal_frac or tv.DEFAULT_FOCAL_FRAC) * max(h, w)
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


class FocalLengthTests(SingleThreaded):
    def test_true_focal_length_gives_the_true_tilt_and_the_guess_does_not(self):
        """A 24 mm-equivalent phone lens is 0.693 x the long side, not the 0.6 guess."""
        for pitch in (5, 9):
            with self.subTest(pitch=pitch):
                image = tilt(pillars(), pitch, focal_frac=0.693)
                told = tv.estimate_correction(image, focal_px=0.693 * 1600)
                guessed = tv.estimate_correction(image)
                self.assertTrue(told["applied"], told["reason"])
                self.assertAlmostEqual(told["correction_deg"], pitch, delta=0.1)
                self.assertLess(guessed["correction_deg"], pitch - 0.4)   # the guess under-reports


class SameAnswerEveryRunTests(unittest.TestCase):
    """The full-size merge differs with free memory (tile size) and threads; the correction must not."""

    def exposures(self):
        rng = np.random.default_rng(1)
        scene = tilt(pillars(2400, 1800), 4).astype(np.float32)
        scene += cv2.resize(rng.normal(0, 12, (450, 600, 3)).astype(np.float32), (2400, 1800))
        return [np.clip(scene * gain, 0, 255).astype(np.float32) for gain in (0.4, 1.0, 1.9)]

    def test_line_picture_is_small_and_identical_with_any_number_of_threads(self):
        images, threads = self.exposures(), cv2.getNumThreads()
        try:
            pictures = []
            for n in (1, 2, 8, 8):
                cv2.setNumThreads(n)
                pictures.append(tv.line_picture(images))
                self.assertEqual(cv2.getNumThreads(), n)            # the rest of the merge keeps its threads
        finally:
            cv2.setNumThreads(threads)
        self.assertEqual(max(pictures[0].shape), tv.WORK_SIZE)
        for picture in pictures[1:]:
            np.testing.assert_array_equal(picture, pictures[0])

    def test_tiles_and_rounding_do_not_change_the_correction(self):
        from core.scheduler import mertens
        images = self.exposures()
        rng, corrections = np.random.default_rng(2), []
        for tile in (0, 1000):
            merged = np.clip(mertens(images, tile, 256)[0] * 255, 0, 255).astype(np.int16)
            merged = np.clip(merged + rng.integers(-1, 2, merged.shape), 0, 255).astype(np.uint8)
            out, diag = tv.correct_perspective_with_diagnostics(merged, None, tv.line_picture(images))
            self.assertTrue(diag["applied"], diag["reason"])
            self.assertEqual(out.shape[1::-1], diag["output_size"])
            corrections.append((diag["correction_deg"], diag["homography"].tolist()))
        self.assertAlmostEqual(corrections[0][0], 4, delta=0.1)
        self.assertEqual(corrections, corrections[:1] * 2)          # exactly equal, not just close
        self.assertLess(tv.measure_verticality(out)[0], 0.1)        # the big photo really is straight

    def test_declined_correction_returns_the_big_photo_untouched(self):
        big = np.full((1800, 2400, 3), 128, np.uint8)
        out, diag = tv.correct_perspective_with_diagnostics(big, None, big[::2, ::2])
        self.assertFalse(diag["applied"])
        self.assertIs(out, big)


class StabilityTests(SingleThreaded):
    def fake_estimates(self, angles):
        """Make the first estimate and the re-estimates on the altered copies return these angles."""
        answers = iter(angles)

        def once(image, focal_px):
            angle = next(answers)
            return {"applied": angle is not None, "correction_deg": angle, "reason": None if angle else "x",
                    "homography": np.eye(3), "output_size": (10, 10)}
        return mock.patch.object(tv, "_estimate_once", side_effect=once)

    def test_clear_lines_still_get_corrected(self):
        diag = tv.estimate_correction(tilt(pillars(), 6))
        self.assertTrue(diag["applied"], diag["reason"])
        self.assertLessEqual(max(diag["stability_deg"]) - min(diag["stability_deg"]), 0.1)

    def test_agreeing_estimates_are_applied(self):
        with self.fake_estimates([5.0, 5.3, 4.8, 5.6]):
            self.assertTrue(tv.estimate_correction(pillars())["applied"])

    def test_disagreeing_estimates_are_declined(self):
        with self.fake_estimates([5.0, 5.3, 6.2, 5.1]):
            diag = tv.estimate_correction(pillars())
        self.assertFalse(diag["applied"])
        self.assertIsNone(diag["homography"])
        self.assertIn("unstable", diag["reason"])

    def test_a_copy_that_finds_no_correction_declines_it(self):
        with self.fake_estimates([5.0, 5.1, None, 5.0]):
            self.assertIn("unstable", tv.estimate_correction(pillars())["reason"])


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


class SafetyTests(SingleThreaded):
    """Rules added after real photos were damaged by 16.6-27 deg 'corrections'."""

    def test_tilt_between_new_and_old_limit_is_now_declined(self):
        image = tilt(pillars(), 20)   # the old 30 deg limit would have applied this
        out, diag = tv.correct_perspective_with_diagnostics(image)
        self.assertFalse(diag["applied"])
        self.assertTrue(diag["reason"].startswith("correction too large"), diag["reason"])
        self.assertTrue(np.array_equal(out, image))

    def _with_measurements(self, before, after):
        """Force the before/after line measurements, keeping the real estimate otherwise."""
        from unittest.mock import patch
        image = tilt(pillars(), 5)      # a tilt the estimator does want to correct
        real_estimate = tv.estimate_correction

        def estimate(img, focal_px=None):
            return {**real_estimate(img, focal_px), "before": before}

        with patch.object(tv, "estimate_correction", side_effect=estimate), \
                patch.object(tv, "measure_verticality", return_value=after):
            return image, *tv.correct_perspective_with_diagnostics(image)

    def test_reused_before_measurement_equals_a_fresh_one(self):
        """The 'before' value comes from the estimate's lines; it must equal re-detecting them."""
        for pitch in (0, 5, -6):
            image = tilt(pillars(), pitch)
            self.assertEqual(tv.estimate_correction(image)["before"], tv.measure_verticality(image))

    def test_correction_that_makes_lines_less_vertical_is_undone(self):
        image, out, diag = self._with_measurements((1.0, 2.0, 20), (3.0, 4.0, 20))
        self.assertFalse(diag["applied"])
        self.assertIn("less vertical", diag["reason"])
        self.assertTrue(np.array_equal(out, image))
        self.assertEqual(diag["residual_deg"], 1.0)   # reports the original's measurement

    def test_correction_that_cannot_be_checked_is_undone(self):
        image, out, diag = self._with_measurements((1.0, 2.0, 20), (None, None, 2))
        self.assertFalse(diag["applied"])
        self.assertIn("could not be checked", diag["reason"])
        self.assertTrue(np.array_equal(out, image))

    def test_improving_correction_is_kept(self):
        image, out, diag = self._with_measurements((2.0, 3.0, 20), (0.1, 0.2, 20))
        self.assertTrue(diag["applied"], diag["reason"])
        self.assertNotEqual(out.shape, image.shape)    # warped and cropped


class SpeedUpEquivalenceTests(unittest.TestCase):
    """The row-window search must select exactly the pixels a full scan selects.

    Exactness matters: changing only the order of tied pixels fed to the line fit
    changed the decision on 15 of 16 real photos.
    """

    def _edges(self):
        gray = tv._to_gray8(tilt(pillars(1200, 900), 6))
        return cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 40, 120)

    def test_window_candidates_equal_full_scan_after_the_distance_test(self):
        edges = self._edges()
        ys, xs = np.nonzero(edges)
        everything = np.column_stack([xs, ys]).astype(np.float64)
        rng = np.random.default_rng(0)
        for _ in range(50):
            origin = np.array([rng.uniform(0, 1200), rng.uniform(0, 900)])
            angle = np.radians(rng.uniform(-25, 25))          # near-vertical, as the detector keeps
            u = np.array([np.sin(angle), np.cos(angle)])
            normal = np.array([-u[1], u[0]])
            full = everything[np.abs((everything - origin) @ normal) <= tv.SNAP_PX]
            cand = tv._near_line_candidates(edges, origin, u)
            fast = cand[np.abs((cand - origin) @ normal) <= tv.SNAP_PX]
            self.assertTrue(np.array_equal(full, fast))       # same pixels, same order

    def test_far_from_vertical_lines_fall_back_to_full_scan(self):
        self.assertIsNone(tv._near_line_candidates(self._edges(), np.array([10.0, 10.0]), np.array([1.0, 0.0])))

    def test_refined_segments_identical_with_and_without_window(self):
        edges = self._edges()
        ys, xs = np.nonzero(edges)
        pts = np.column_stack([xs, ys]).astype(np.float64)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 40, minLineLength=45, maxLineGap=5).reshape(-1, 4)
        for seg in lines.astype(np.float64)[:30]:
            if tv._angle_from_vertical(seg[None])[0] <= tv.NEAR_VERTICAL_DEG:
                self.assertTrue(np.array_equal(tv._refine_segment(seg, pts),
                                               tv._refine_segment(seg, pts, edges)))


if __name__ == "__main__":
    unittest.main()
