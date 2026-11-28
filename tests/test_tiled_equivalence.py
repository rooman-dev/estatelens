"""Tiled vs whole-image fusion (core/scheduler.py mertens), single-threaded.

cv2.setNumThreads(1) is required: with 8 threads two identical whole-image runs on a
real bracket differed by up to 6e-7, so byte comparisons would be flaky.

What can be asserted, and why:
  * one tile: tiled must equal whole byte for byte (it takes the same code path);
  * repeat runs, tiled or whole, must be byte-identical;
  * every pixel must be covered by a positive tile weight (the blend divides by it);
  * a featureless scene gives no seams.
What cannot: multi-tile output equal to whole-image output. The design is
approximate (a 1/8-size guide fixes tile tone). On a real 1956x2620 bracket the
tiled result was on average 7.8 levels brighter (mean |diff| 8.24, max 81).
That gap is recorded below as an expected failure, not hidden.
"""

import unittest

import cv2
import numpy as np

from core.scheduler import feather, mertens, tile_starts


def bracket(width=192, height=144):
    """The interior-like scene from test_tiled_fusion.py, at three exposures."""
    y, x = np.mgrid[:height, :width]
    scene = np.stack([35 + 0.6 * x + 0.2 * y,
                      45 + 0.4 * x + 0.35 * y,
                      60 + 0.3 * x + 0.25 * y], axis=2).astype(np.float32)
    scene[20:100, 80:160] = [240, 230, 200]
    return [np.clip(scene * s, 0, 255).astype(np.float32) for s in (0.45, 1.0, 1.8)]


class SingleThreaded(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._threads = cv2.getNumThreads()
        cv2.setNumThreads(1)

    @classmethod
    def tearDownClass(cls):
        cv2.setNumThreads(cls._threads)


class TileLayoutTests(unittest.TestCase):
    CASES = [(2620, 2048, 256), (5000, 2048, 256), (300, 96, 24), (1000, 300, 40), (144, 96, 24)]

    def test_tiles_cover_the_axis_with_at_least_the_requested_overlap(self):
        for length, size, overlap in self.CASES:
            with self.subTest(length=length, size=size, overlap=overlap):
                starts = tile_starts(length, size, overlap)
                self.assertEqual(starts[0], 0)
                self.assertEqual(starts[-1] + size, length)
                for a, b in zip(starts, starts[1:]):
                    self.assertGreaterEqual(a + size - b, overlap)

    def test_image_no_larger_than_a_tile_is_one_tile(self):
        self.assertEqual(tile_starts(2048, 2048, 256), [0])
        self.assertEqual(tile_starts(100, 2048, 256), [0])

    def test_every_pixel_gets_positive_blend_weight(self):
        """mertens() divides by the summed feather weights, so a zero would be a NaN.
        The weights need not sum to 1 (measured up to 2.0); only coverage matters."""
        for length, size, overlap in self.CASES:
            with self.subTest(length=length, size=size, overlap=overlap):
                total = np.zeros(length, np.float32)
                for start in tile_starts(length, size, overlap):
                    stop = min(start + size, length)
                    total[start:stop] += feather(length, start, stop, overlap)
                self.assertGreater(float(total.min()), 0.0)


class EquivalenceTests(SingleThreaded):
    def test_single_tile_is_byte_identical_to_whole(self):
        """Image exactly one tile in size: the boundary case of the one-tile shortcut."""
        frames = bracket(192, 144)
        whole, _ = mertens(frames, tile_size=0, overlap=24)
        tiled, count = mertens(frames, tile_size=192, overlap=24)
        self.assertEqual(count, 1)
        self.assertTrue(np.array_equal(tiled, whole))

    def test_whole_image_fusion_repeats_byte_for_byte(self):
        frames = bracket()
        first, _ = mertens(frames, tile_size=0, overlap=24)
        second, _ = mertens(frames, tile_size=0, overlap=24)
        self.assertTrue(np.array_equal(first, second))

    def test_tiled_fusion_repeats_byte_for_byte(self):
        frames = bracket()
        first, count = mertens(frames, tile_size=96, overlap=24, guide_factor=4)
        second, _ = mertens(frames, tile_size=96, overlap=24, guide_factor=4)
        self.assertGreater(count, 1)
        self.assertTrue(np.array_equal(first, second))

    def test_featureless_scene_has_no_tile_seams(self):
        """Measured max difference 1.2e-7 (float rounding) across 12 tiles."""
        frames = [np.full((300, 400, 3), v, np.float32) for v in (40.0, 120.0, 220.0)]
        whole, _ = mertens(frames, tile_size=0, overlap=24, guide_factor=4)
        tiled, count = mertens(frames, tile_size=128, overlap=24, guide_factor=4)
        self.assertEqual(count, 12)
        self.assertLess(float(np.abs(tiled - whole).max()), 1e-5)

    @unittest.expectedFailure
    def test_known_gap_multi_tile_output_is_not_byte_identical_to_whole(self):
        """Fails today by design (see module docstring). If this starts passing,
        tiled fusion has become exact: remove the decorator."""
        frames = bracket()
        whole, _ = mertens(frames, tile_size=0, overlap=24, guide_factor=4)
        tiled, count = mertens(frames, tile_size=96, overlap=24, guide_factor=4)
        self.assertGreater(count, 1)
        to8 = lambda img: np.clip(img * 255, 0, 255).astype(np.uint8)  # noqa: E731
        self.assertTrue(np.array_equal(to8(tiled), to8(whole)))


if __name__ == "__main__":
    unittest.main()
