"""LumaMerge (processing/lumamerge.py): known camera movement in, aligned frames out.

Scenes are generated, so the true movement is known exactly. No real photo is involved.
"""

import unittest

import cv2
import numpy as np

from processing import lumamerge as L

H, W, PAD = 900, 1200, 100


def scene(seed):
    rng = np.random.default_rng(seed)
    h, w = H + 2 * PAD, W + 2 * PAD
    img = np.full((h, w), rng.uniform(40, 110), np.float32)
    for _ in range(60):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        end = (x + int(rng.integers(20, 240)), y + int(rng.integers(20, 240)))
        cv2.rectangle(img, (x, y), end, float(rng.uniform(5, 245)), -1)
    texture = cv2.resize(rng.normal(0, 6, (h // 3, w // 3)).astype(np.float32), (w, h))
    return np.clip(img + texture, 0, 255)


def expose(gray, ev, seed):
    light = np.clip((gray / 255) ** 2.2 * 2.0 ** ev, 0, 1)
    light = np.clip(light + np.random.default_rng(seed).normal(0, 0.001, light.shape), 0, 1)
    return np.dstack([light ** (1 / 2.2) * 255] * 3).astype(np.float32)


def movement(dx, dy, degrees=0.0):
    a = np.radians(degrees)
    return np.array([[np.cos(a), -np.sin(a), dx], [np.sin(a), np.cos(a), dy], [0, 0, 1]])


def bracket(seed, moves, evs):
    world = scene(seed)
    crop = np.array([[1, 0, -PAD], [0, 1, -PAD], [0, 0, 1.0]])
    return [expose(cv2.warpPerspective(world, crop @ m, (W, H)), ev, seed + k)
            for k, (m, ev) in enumerate(zip(moves, evs))]


def offset(reference, image):
    """Typical distance between matching blocks: a measurement alignment is not fitted to."""
    return L.block_residual(L._work_view(reference, 1.0), L._work_view(image, 1.0))


class AlignTests(unittest.TestCase):
    def test_dark_rotated_far_moved_frames_are_lined_up(self):
        """-4 EV, rotation and shifts past AlignMTB's 63 px limit: all three broke the old method."""
        for seed in range(3):
            moves = [movement(75, -70, 1.0), np.eye(3), movement(-40, 30, -0.8)]
            frames = bracket(seed, moves, (-4, 0, 4))
            result = L.align_frames(frames, crop=False)
            with self.subTest(seed=seed):
                self.assertEqual(result.uncertain, [])
                for k in (0, 2):
                    self.assertLess(offset(frames[1], result.images[k]), 1.5)

    def test_reference_pixels_are_untouched(self):
        frames = bracket(1, [movement(20, 5), np.eye(3), np.eye(3)], (-2, 0, 2))
        result = L.align_frames(frames, crop=False)
        self.assertTrue(np.array_equal(result.images[1], frames[1]))

    def test_frames_that_already_match_are_not_resampled(self):
        frames = bracket(2, [np.eye(3)] * 3, (-2, 0, 2))
        result = L.align_frames(frames)
        self.assertEqual(result.methods, ["none", "reference", "none"])
        self.assertTrue(all(a is b for a, b in zip(result.images, frames)))
        self.assertIsNone(result.note)

    def test_output_is_cropped_to_the_area_every_frame_covers(self):
        frames = bracket(3, [movement(40, 0), np.eye(3), movement(0, -30)], (-2, 0, 2))
        result = L.align_frames(frames)
        h, w = result.images[0].shape[:2]
        self.assertTrue(all(i.shape == result.images[0].shape for i in result.images))
        self.assertTrue(H - 45 <= h <= H - 28 and W - 55 <= w <= W - 38, (h, w))

    def test_frames_of_different_scenes_are_reported_not_forced_together(self):
        frames = [bracket(s, [np.eye(3)], (0,))[0] for s in (10, 11, 12)]
        result = L.align_frames(frames)
        self.assertEqual(result.uncertain, [0, 2])
        self.assertIn("2 of 3 frames", result.note)

    def test_parallax_is_reported(self):
        """Two halves that moved by different amounts: no single movement can line both up."""
        base = bracket(4, [np.eye(3)], (0,))[0]
        other = base.copy()
        for row, shift in ((slice(0, 300), 24), (slice(300, 600), -24), (slice(600, 900), 8)):
            other[row] = np.roll(base[row], shift, axis=1)
        self.assertIn(0, L.align_frames([other, base, base]).uncertain)

    def test_featureless_frames_do_not_crash_and_are_not_moved(self):
        for value in (0, 128, 255):
            frames = [np.full((200, 300, 3), value, np.float32)] * 3
            result = L.align_frames(frames)
            self.assertEqual(result.methods, ["none", "reference", "none"])

    def test_impossible_movements_are_rejected(self):
        self.assertTrue(L.plausible(movement(60, 40, 2), W, H))
        for bad in (movement(0, 0, 20), movement(500, 0), np.diag([1.5, 1.5, 1.0]), np.zeros((3, 3)), None):
            self.assertFalse(L.plausible(bad, W, H))


class TwoExposureTests(unittest.TestCase):
    """A bright sky above a dark gate, shot 3.6 stops apart, as in house 1 photo 12."""
    RATIO = 12.5

    def _frames(self, sky=0.12, gate=0.002):
        light = np.full((960, 640), sky, np.float32)
        light[500:] = gate * (1 + 0.5 * np.sin(np.arange(640) / 6))      # planks
        light += np.random.default_rng(0).normal(0, 0.0002, light.shape)
        def developed(x):
            x = np.clip(x, 0, 1)
            return np.dstack([255 * np.where(x < 0.018, 4.5 * x, 1.099 * np.maximum(x, 1e-6) ** 0.45 - 0.099)] * 3
                             ).astype(np.float32)
        return [developed(light), developed(light * self.RATIO)]

    @staticmethod
    def _merge(images):
        return cv2.createMergeMertens().process(images)

    def test_dark_parts_beside_a_bright_sky_are_not_black(self):
        dark, bright = frames = self._frames()
        plain = self._merge(frames)
        self.assertGreater((plain.mean(axis=2) < 0).mean(), 0.05)           # the fault is there
        out = L.merge_two(frames, self.RATIO, self._merge)
        self.assertGreaterEqual(out.min(), 0)
        gate, shown = 255 * out[600:].mean(), bright[600:].mean()
        self.assertGreater(gate, 0.6 * shown)
        self.assertLess(gate, 1.4 * shown)
        self.assertLess(out[:300].mean(), 0.98)                             # the sky does not blow out
        self.assertGreater(255 * L.merge_two(frames, None, self._merge)[600:].mean(), 0.6 * shown)     # not RAW

    def test_a_merge_without_the_fault_stays_as_it_is(self):
        frames = self._frames(sky=0.05, gate=0.03)
        self.assertTrue(np.array_equal(L.merge_two(frames, self.RATIO, self._merge), self._merge(frames)))

    def test_only_exactly_two_exposures_are_merged_that_way(self):
        from unittest.mock import patch
        from core.prototype import merge_exposures
        with patch("processing.lumamerge.merge_two", return_value="two") as two:
            self.assertEqual(merge_exposures([1, 2], {"pair": 12.5}, len), "two")
            self.assertEqual(merge_exposures([1, 2, 3], {}, len), 3)
            self.assertEqual(merge_exposures([1, 2, 3], {"pair": 12.5}, len), 3)
        two.assert_called_once()


class DarkRoomTests(unittest.TestCase):
    def _photo(self, level):
        ramp = np.tile(np.linspace(0, 2 * level, 400), (300, 1))
        return np.dstack([np.clip(ramp, 0, 255).astype(np.uint8)] * 3)

    def _median(self, rgb):
        return float(np.median(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 0])) / 2.55

    def test_dark_interior_is_lifted_toward_the_limit_but_not_past_it(self):
        dark = self._photo(45)
        before, after = self._median(dark), self._median(L.lift_dark_room(dark, True))
        self.assertGreater(after, before + 3)
        self.assertLess(after, L.DARK_ROOM_L)

    def test_bright_rooms_exteriors_and_black_frames_are_unchanged(self):
        for photo, interior in ((self._photo(130), True), (self._photo(45), False),
                                (np.zeros((300, 400, 3), np.uint8), True)):
            self.assertTrue(np.array_equal(L.lift_dark_room(photo, interior), photo))

    def test_black_stays_black_and_white_stays_white(self):
        photo = self._photo(45)
        photo[:5], photo[5:10] = 0, 255
        out = L.lift_dark_room(photo, True)
        self.assertEqual(int(out[:5].max()), 0)
        self.assertGreaterEqual(int(out[5:10].min()), 254)


if __name__ == "__main__":
    unittest.main()
