"""Exposure fusion (LumaMerge, currently in core/prototype.py): known inputs, known outputs.

Single-threaded OpenCV throughout, so repeat runs can be compared byte for byte.
"""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from core.prototype import enhance, find_frames, fuse_to_image
from processing.lumamerge import align_frames


def gradient_scene(width=320, height=240, seed=0):
    """Smooth gradients plus coloured rectangles, float32 RGB in 0-255.

    Gradients matter: AlignMTB returned (-63, -63) even for identical images when
    most of a synthetic frame was one flat value, while real photos and this scene
    align exactly.
    """
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:height, :width].astype(np.float32)
    img = np.dstack([40 + 60 * x / width + 30 * np.sin(y / 37),
                     50 + 50 * y / height + 20 * np.cos(x / 23),
                     70 + 40 * np.sin((x + y) / 51)]).astype(np.float32)
    for _ in range(25):
        x0, y0 = int(rng.integers(0, width - 60)), int(rng.integers(0, height - 60))
        x1, y1 = x0 + int(rng.integers(20, 120)), y0 + int(rng.integers(20, 120))
        cv2.rectangle(img, (x0, y0), (x1, y1), tuple(float(v) for v in rng.uniform(60, 230, 3)), -1)
    return np.clip(img, 0, 255)


class SingleThreaded(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._threads = cv2.getNumThreads()
        cv2.setNumThreads(1)

    @classmethod
    def tearDownClass(cls):
        cv2.setNumThreads(cls._threads)


class MertensTests(SingleThreaded):
    def test_identical_frames_reproduce_the_frame(self):
        """Fusion weights sum to 1 per pixel, so blending three copies of one image
        must return that image. Measured error was 1e-4 levels; 0.01 allows rounding."""
        img = gradient_scene()
        fused = cv2.createMergeMertens().process([img, img, img])
        self.assertLess(float(np.abs(fused * 255 - img).max()), 0.01)

    def test_window_detail_only_in_dark_frame_survives_fusion(self):
        """EV -2/0/+2 of a dim room with a window 25x brighter. The window is clipped
        flat in the middle and bright frames; fusion must bring back its texture.
        Threshold: at least half the dark frame's window texture (measured: 20.6 vs 22.5).
        Not asserted: an unclipped window. Mertens output exceeded 1.0 there and
        36% of window pixels still clip after the prototype's np.clip."""
        rng = np.random.default_rng(1)
        h, w = 120, 160
        texture = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), 1.5) * 0.3 + 1
        radiance = np.full((h, w), 0.08, np.float32)
        radiance[30:90, 90:150] = 2.0
        radiance = (radiance * texture)[:, :, None] * np.array([0.6, 0.9, 1.2], np.float32)
        frames = [(np.clip(radiance * s, 0, 1) ** (1 / 2.2) * 255).astype(np.float32) for s in (0.25, 1, 4)]
        window = (slice(35, 85), slice(95, 145))

        self.assertEqual(float(frames[1][window].std()), 0.0)  # middle exposure: window clipped flat
        fused = np.clip(cv2.createMergeMertens().process(frames) * 255, 0, 255)
        self.assertGreaterEqual(float(fused[window].std()), 0.5 * float(frames[0][window].std()))


class AlignTests(SingleThreaded):
    def test_known_shift_is_undone(self):
        base = gradient_scene(seed=3)
        bright = np.clip(base * 1.8, 0, 255)
        shifted = cv2.warpAffine(bright, np.float32([[1, 0, 4], [0, 1, -3]]), (320, 240),
                                 borderMode=cv2.BORDER_REFLECT)
        out = align_frames([base * 0.5, base, shifted], crop=False).images
        inner = (slice(16, -16), slice(16, -16))
        self.assertTrue(np.array_equal(out[1], base))  # the middle frame is the reference
        self.assertGreater(float(np.abs(shifted[inner] - bright[inner]).mean()), 5.0)
        self.assertLess(float(np.abs(out[2][inner] - bright[inner]).mean()), 0.5)


class FuseToImageTests(SingleThreaded):
    def _write_bracket(self, folder, images):
        for name, img in zip("abc", images):
            img16 = (img / 255 * 65535).astype(np.uint16)
            cv2.imwrite(str(folder / f"{name}.tif"), cv2.cvtColor(img16, cv2.COLOR_RGB2BGR))
        return find_frames(folder)

    def test_identical_tiff_bracket_round_trips_and_repeats(self):
        img = gradient_scene()
        with tempfile.TemporaryDirectory() as d:
            frames = self._write_bracket(Path(d), [img] * 3)
            out1, note = fuse_to_image(frames, half_size=False, do_align=True, do_perspective=False)
            out2, _ = fuse_to_image(frames, half_size=False, do_align=True, do_perspective=False)
        source = (img / 255 * 65535).astype(np.uint16).astype(np.float32) * 255 / 65535
        self.assertEqual(out1.dtype, np.uint8)
        self.assertEqual(out1.shape, (240, 320, 3))
        self.assertIsNone(note)
        self.assertTrue(np.array_equal(out1, out2))
        # The prototype truncates to uint8 (astype) instead of rounding, so a fused value of
        # 99.9999 for a source of exactly 100 becomes 99: the bound is one level, inclusive.
        self.assertLessEqual(float(np.abs(out1.astype(np.float32) - source).max()), 1.0)

    def test_progress_reports_steps_without_changing_the_result(self):
        """The app's pipeline view passes `progress`; the output must be byte-identical without it."""
        img = gradient_scene()
        reports = []
        with tempfile.TemporaryDirectory() as d:
            frames = self._write_bracket(Path(d), [img * 0.5, img, np.clip(img * 1.6, 0, 255)])
            plain, plain_note = fuse_to_image(frames, half_size=False, do_align=True, do_perspective=True)
            watched, watched_note = fuse_to_image(frames, half_size=False, do_align=True, do_perspective=True,
                                                  progress=lambda *r: reports.append(r))
        self.assertTrue(np.array_equal(plain, watched))
        self.assertEqual(plain_note, watched_note)
        # Every step starts before it ends, in pipeline order; enhance is left running for the caller.
        order = [(step, status) for step, status, _note in reports]
        self.assertEqual([s for s in order if s[1] != "running" or s[0] == "enhance"],
                         [("read", "done"), ("align", "done"), ("merge", "done"), ("straighten", "done"),
                          ("enhance", "running")])
        self.assertEqual(order[:3], [("read", "running")] * 3)   # one report per frame
        self.assertEqual(reports[3][2], "3 frames, 320×240")

    def test_progress_marks_switched_off_steps_skipped(self):
        img = gradient_scene()
        reports = []
        with tempfile.TemporaryDirectory() as d:
            frames = self._write_bracket(Path(d), [img] * 3)
            fuse_to_image(frames, half_size=False, do_align=False, do_perspective=False,
                          progress=lambda *r: reports.append(r))
        self.assertIn(("align", "skipped", "off"), reports)
        self.assertIn(("straighten", "skipped", "off"), reports)

    def test_frames_of_different_sizes_are_rejected(self):
        img = gradient_scene()
        with tempfile.TemporaryDirectory() as d:
            frames = self._write_bracket(Path(d), [img, img, img[:100]])
            with self.assertRaisesRegex(ValueError, "different sizes"):
                fuse_to_image(frames, half_size=False, do_align=False, do_perspective=False)


class EnhanceTests(unittest.TestCase):
    def test_zero_clip_and_unit_saturation_is_identity(self):
        img = gradient_scene().astype(np.uint8)
        self.assertTrue(np.array_equal(enhance(img, clahe_clip=0, saturation=1.0), img))

    def test_saturation_boost_clips_instead_of_wrapping(self):
        img = np.zeros((4, 4, 3), np.uint8)
        img[:] = (200, 40, 40)  # HSV saturation 204
        out = enhance(img, clahe_clip=0, saturation=1.25)  # 204 * 1.25 = 255, not wrapped to a low value
        self.assertEqual(int(cv2.cvtColor(out, cv2.COLOR_RGB2HSV)[0, 0, 1]), 255)


if __name__ == "__main__":
    unittest.main()
