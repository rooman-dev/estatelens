"""Sky edges, night rule and light warning (processing/sky_blend.py): known mixtures, known answers."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from processing import aeroswap as A, sky_blend as B, sky_presets as P

OLD, LEAF = np.array((205, 208, 212), np.uint8), np.array((30, 40, 22), np.uint8)
BLUE_HOUR = next(p for p in P.PRESETS if P.kind(p) == "blue-hour")


def mixed(cover, new=OLD):
    """The exact photo of dark leaves covering 1 - `cover` of each pixel, mixed in linear light."""
    c = cover[:, :, None]
    return B.to_srgb(c * B.to_linear(new[None, None]) + (1 - c) * B.to_linear(LEAF[None, None])).astype(np.uint8)


def tree(size=1500):
    """Sky with a crown of thin twigs; the model is unsure of the crown, as it is in real photos."""
    big = np.ones((size * 2, size * 2), np.float32)
    rng = np.random.default_rng(4)
    for _ in range(420):
        x, y = rng.integers(size // 2, size * 3 // 2, 2)
        dx, dy = rng.integers(-260, 260, 2)
        cv2.line(big, (int(x), int(y)), (int(x + dx), int(y + dy)), 0, int(rng.integers(4, 16)))
    big[int(size * 1.7):] = 0
    cover = cv2.resize(cv2.GaussianBlur(big, (0, 0), 1.2), (size, size), interpolation=cv2.INTER_AREA)
    prob = np.clip(cv2.GaussianBlur(cover, (0, 0), 20) * 1.3 - .3, 0, 1)
    prob[int(size * .86):] = 0
    prob[:40] = 1
    return cover, prob.astype(np.float32)


class TreeTests(unittest.TestCase):
    def test_twigs_stay_dark_and_have_no_pale_rim(self):
        cover, prob = tree()
        photo = mixed(cover)
        crown = np.s_[150:1200, 250:1250]
        for colour in ((120, 175, 230), (240, 150, 90), (10, 40, 120)):        # pale, golden, dark
            sky = np.full_like(photo, colour)
            joined = B.open_sky(prob)
            alpha = A.refine_alpha(photo, joined)
            edges = B.Edges(photo, joined, alpha)
            share = B.coverage(photo, joined, alpha, edges)
            result = B.recolour(photo, photo, sky, share, edges)
            ideal = mixed(cover, np.array(colour, np.uint8))
            with self.subTest(sky=colour):
                error = np.abs(result[crown].astype(int) - ideal[crown])
                pasted = A.composite(photo, sky, alpha)                 # what a soft mask alone gives
                old_error = np.abs(pasted[crown].astype(int) - ideal[crown])
                self.assertLess(error.mean(), 0.25 * old_error.mean())
                dark = cover[crown] < 0.02
                self.assertLess(int(np.percentile(result[crown][dark].max(axis=1), 99)), 60)
                pale = (result[crown].astype(int) - ideal[crown]).min(axis=2) > 40
                self.assertLess(float(pale.mean()), 0.01)

    def test_nothing_glows(self):
        """Never brighter than the brighter of the photo and the new sky."""
        cover, prob = tree(600)
        photo = mixed(cover)
        result = A.replace_sky(photo, True, np.full((50, 50, 3), (90, 130, 200), np.uint8), prob, strength=0)
        if result.applied:
            self.assertTrue(np.all(result.image <= np.maximum(photo, 215)))

    def test_linear_light_round_trip_is_exact(self):
        values = np.arange(256, dtype=np.uint8)
        np.testing.assert_array_equal(B.to_srgb(B.to_linear(values)), values)

    def test_half_covered_pixel_is_mixed_in_linear_light(self):
        photo = np.full((200, 300, 3), OLD)
        photo[80:] = LEAF
        half = B.to_srgb((B.to_linear(OLD) + B.to_linear(LEAF)) / 2)
        photo[80] = half
        prob = np.zeros((200, 300), np.float32)
        prob[:81] = 1
        prob[80] = .5
        result = A.replace_sky(photo, True, np.full((9, 9, 3), (20, 40, 130), np.uint8), prob, strength=0)
        above = result.image[78, 150]                       # the new sky just above
        wanted = B.to_srgb((B.to_linear(above) + B.to_linear(LEAF)) / 2)
        self.assertLessEqual(int(np.abs(result.image[80, 150].astype(int) - wanted).max()), 10)
        np.testing.assert_array_equal(result.image[90:], photo[90:])

    def test_unsure_photo_is_kept_when_the_trial_shows_a_halo(self):
        from unittest.mock import patch
        cover, prob = tree(600)
        photo = mixed(cover)
        why = "mask is unsure around trees (60% of the sky area)"
        with patch.object(A, "check_safe", return_value=why):
            self.assertTrue(A.replace_sky(photo, True, prob=prob).applied)
            for check in ("halo_share", "spill_share"):
                with patch.object(B, check, return_value=.5):
                    result = A.replace_sky(photo, True, prob=prob)
                    self.assertEqual((result.applied, result.reason), (False, why))


class HouseTests(unittest.TestCase):
    def house(self, height=400, width=600, line=200):
        photo = np.full((height, width, 3), (190, 190, 192), np.uint8)
        photo[line:] = (90, 70, 60)
        prob = np.zeros((height, width), np.float32)
        prob[:line] = 1
        return photo, prob

    def test_sky_reflected_in_a_window_is_left_alone(self):
        photo, prob = self.house()
        photo[260:340, 200:300] = (190, 190, 192)
        prob[260:340, 200:300] = .97
        result = A.replace_sky(photo, True, prob=prob, strength=0)
        self.assertTrue(result.applied)
        np.testing.assert_array_equal(result.image[210:], photo[210:])

    def test_busy_hill_is_not_taken_for_a_tree(self):
        """A rocky slope under a dull sky, where the model is unsure: patches of new sky landed on it."""
        photo, prob = self.house(1200, 1800, 600)
        photo[:600] = (120, 124, 135)
        rocks = cv2.GaussianBlur(np.random.default_rng(0).normal(0, 1, (600, 1800)).astype(np.float32), (0, 0), 3)
        photo[600:] = np.clip(np.array((105, 105, 112)) + (rocks / rocks.std() * 16)[:, :, None], 80, 160).astype(np.uint8)
        prob[560:800] = np.linspace(1, 0, 240, dtype=np.float32)[:, None]
        joined = B.open_sky(prob)
        alpha = A.refine_alpha(photo, joined)
        cover = B.coverage(photo, joined, alpha, B.Edges(photo, joined, alpha))
        self.assertLessEqual(float(cover[620:].mean()), float(alpha[620:].mean()) + 0.01)

    def test_dark_blue_sky_between_white_clouds_is_replaced(self):
        photo, prob = self.house(1200, 1800, 900)
        clouds = cv2.GaussianBlur(np.random.default_rng(5).normal(0, 1, (900, 1800)).astype(np.float32), (0, 0), 22)
        white = B.ramp(clouds / clouds.std(), (-.3, 1.2))[:, :, None]
        photo[:900] = np.rint(np.array((55, 80, 125)) * (1 - white) + 245 * white).astype(np.uint8)
        prob[:900] = .94
        prob[:60] = 1
        new = np.full((9, 9, 3), (120, 175, 230), np.uint8)
        result = A.replace_sky(photo, True, new, prob, strength=0)
        self.assertGreater(float(np.percentile(result.image[:880, :, 2], 1)), 200)

    def strip(self, soft):
        """A white strip above the roof that the model did not call sky: merge glow, or a painted trim."""
        photo, prob = self.house(1200, 1800, 600)
        rows = np.arange(1200)
        rise = np.clip((rows - 580) / 16, 0, 1) if soft else (rows >= 588).astype(float)
        for y in range(570, 600):
            photo[y] = np.rint(190 + 50 * rise[y])
        prob[586:600] = .2
        return A.replace_sky(photo, True, np.full((9, 9, 3), (20, 40, 130), np.uint8), prob, strength=0), photo

    def test_glow_above_a_roof_goes_but_a_white_trim_stays(self):
        glow, _ = self.strip(soft=True)
        self.assertLess(int(glow.image[560:599, 900, 0].max()), 90)
        trim, photo = self.strip(soft=False)
        self.assertGreater(int(trim.image[591:597, 900, 0].min()), 200)

    def test_new_sky_gets_the_noise_of_the_photo_and_a_paler_horizon(self):
        photo, prob = self.house()
        noise = np.random.default_rng(1).normal(0, 4, photo.shape[:2])
        noisy = np.clip(photo + noise[:, :, None], 0, 255).astype(np.uint8)
        flat = np.full((400, 600, 3), (100, 140, 190), np.uint8)
        clean, grainy = (A.replace_sky(x, True, flat, prob, strength=0).image for x in (photo, noisy))
        self.assertLess(float(clean[20:60, :, 1].std()), 1)
        self.assertAlmostEqual(float(grainy[20:60, :, 1].std()), 4, delta=1)
        self.assertGreater(int(clean[190, 300, 0]), int(clean[5, 300, 0]) + 5)
        again = A.replace_sky(noisy, True, flat, prob, strength=0).image
        np.testing.assert_array_equal(grainy, again)


class ThreadTests(unittest.TestCase):
    def test_same_photo_gives_the_same_file_every_time(self):
        cover, prob = tree(900)
        photo = mixed(cover)
        photo = np.clip(photo + np.random.default_rng(2).normal(0, 4, photo.shape), 0, 255).astype(np.uint8)
        first, again = (A.replace_sky(photo, True, prob=prob, sky_path=P.DEFAULT) for _ in range(2))
        self.assertTrue(first.applied, first.reason)
        np.testing.assert_array_equal(first.image, again.image)

    def test_an_error_in_a_thread_is_not_lost(self):
        def fail(y, end):
            raise RuntimeError("no memory")
        with self.assertRaisesRegex(RuntimeError, "no memory"):
            B.each(fail, B.strips(2000))


class NightAndLightTests(unittest.TestCase):
    def photo(self, sky_colour):
        photo = np.full((200, 300, 3), (15, 15, 18), np.uint8)
        photo[120:160, 40:200] = (150, 120, 80)                 # a lit house front
        photo[:80] = sky_colour
        prob = np.zeros((200, 300), np.float32)
        prob[:80] = 1
        return photo, prob

    def test_night_and_sunset_photos_only_take_a_blue_hour_sky_chosen_by_hand(self):
        for colour in ((40, 45, 70), (190, 120, 105)):          # night, sunset
            photo, prob = self.photo(colour)
            for path in (None, *P.PRESETS):
                with self.subTest(colour=colour, sky=path and path.stem):
                    by_itself = A.replace_sky(photo, True, prob=prob, sky_path=path)
                    self.assertFalse(by_itself.applied)
                    self.assertTrue(A.is_night(by_itself.reason))
                    self.assertEqual(A.short_reason(by_itself.reason), "night or dusk")
                    by_hand = A.replace_sky(photo, True, prob=prob, sky_path=path, chosen=True)
                    self.assertEqual(by_hand.applied, P.type_of(path) == "blue-hour")

    def test_nearly_black_photo_is_offered_no_sky_at_all(self):
        photo, prob = self.photo((25, 25, 40))
        photo[80:] = (20, 20, 22)
        for path in (None, *P.PRESETS):
            result = A.replace_sky(photo, True, prob=prob, sky_path=path, chosen=True)
            self.assertEqual((result.applied, result.reason), (False, "Too dark to replace the sky cleanly"))
            self.assertFalse(A.is_night(result.reason))

    def test_saving_refuses_a_day_sky_on_a_night_photo(self):
        photo, prob = self.photo((40, 45, 70))
        with tempfile.TemporaryDirectory() as d:
            source, out = Path(d) / "n.png", Path(d) / "out.jpg"
            cv2.imwrite(str(source), photo[:, :, ::-1])
            with self.assertRaisesRegex(ValueError, "night or dusk"):
                A.save_sky_version(source, out, True, P.DEFAULT, prob)
            self.assertFalse(out.exists())
            self.assertTrue(A.save_sky_version(source, out, True, BLUE_HOUR, prob).applied)

    def test_strong_light_on_a_grey_day_warns_but_never_blocks(self):
        grey, prob = self.photo((190, 190, 192))
        blue, _ = self.photo((110, 150, 215))
        for path in P.PRESETS:
            result = A.replace_sky(grey, True, prob=prob, sky_path=path)
            self.assertTrue(result.applied)
            strong = path.stem[:2] in ("01", "02", "03", "04", "08")
            self.assertEqual(result.warning, A.LIGHT_WARNING if strong else None, path.stem)
            self.assertIsNone(A.replace_sky(blue, True, prob=prob, sky_path=path).warning)


if __name__ == "__main__":
    unittest.main()
