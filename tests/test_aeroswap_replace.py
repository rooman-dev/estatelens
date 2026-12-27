"""AeroSwap sky replacement (processing/aeroswap.py): known inputs, known outputs."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from processing import aeroswap as A, sky_presets


def scene(height=200, width=300, skyline=80):
    """Grey sky over a brown 'house' with a sharp horizontal roof line at `skyline`."""
    img = np.empty((height, width, 3), np.uint8)
    img[:skyline] = (200, 200, 205)
    img[skyline:] = (120, 90, 60)
    return img


def sky_prob(height=200, width=300, skyline=80, value=1.0):
    prob = np.zeros((height, width), np.float32)
    prob[:skyline] = value
    return prob


class SafetyTests(unittest.TestCase):
    def test_confident_interior_is_skipped_without_running_the_model(self):
        img = scene()
        result = A.replace_sky(img, exterior=False)  # no prob given: the model must not be needed
        self.assertFalse(result.applied)
        self.assertIsNone(result.image)
        self.assertIn("interior", result.reason)

    def test_unsure_scene_is_left_alone_even_with_a_clean_sky_mask(self):
        """A missed sky is a small problem; a sky on a ceiling is not. No prob: the model must not run."""
        self.assertFalse(A.replace_sky(scene(), exterior=None, prob=sky_prob()).applied)
        from unittest.mock import patch
        with patch.object(A, "sky_probability", side_effect=AssertionError("model was run")):
            self.assertIn("not sure", A.replace_sky(scene(), exterior=None).reason)

    def test_deep_blue_sky_darker_than_a_sunlit_building_is_replaced(self):
        photo = np.empty((200, 300, 3), np.uint8)
        photo[:80], photo[80:] = (70, 120, 190), (225, 215, 195)
        self.assertTrue(A.replace_sky(photo, exterior=True, prob=sky_prob()).applied)

    def test_scene_verdict_maps_scenesense_three_ways(self):
        from unittest.mock import patch
        with patch("processing.scenesense.is_exterior", return_value=(True, 0.9)):
            self.assertIs(A.scene_verdict(scene()), True)
        with patch("processing.scenesense.is_exterior", return_value=(False, 0.8)):
            self.assertIs(A.scene_verdict(scene()), False)
        with patch("processing.scenesense.is_exterior", return_value=(False, 0.2)):
            self.assertIsNone(A.scene_verdict(scene()))

    def test_each_rule_has_its_own_reason(self):
        self.assertIn("too little sky", A.check_safe(sky_prob(skyline=2), True))
        self.assertIn("almost all sky", A.check_safe(sky_prob(skyline=195), True))
        low_sky = np.zeros((200, 300), np.float32)
        low_sky[60:140] = 1.0                       # a 'sky' band that doesn't touch the top
        self.assertIn("top edge", A.check_safe(low_sky, True))
        unsure = sky_prob()
        unsure[:80, :150] = 0.55                    # half of the sky area is ~0.5
        self.assertIn("unsure", A.check_safe(unsure, True))

    def test_clean_mask_passes(self):
        self.assertIsNone(A.check_safe(sky_prob(), True))
        self.assertIsNone(A.check_safe(sky_prob(), True, scene()))  # bright sky over a darker house

    def test_night_or_dusk_photo_gets_no_daytime_sky(self):
        """Sky brighter than the ground, but dark in absolute terms: a night shot. Any camera, any size."""
        night = np.empty((200, 300, 3), np.uint8)
        night[:80] = (40, 45, 70)     # dim dusk sky (LAB L ~ 20/100)
        night[80:] = (10, 10, 12)     # near-black ground
        night[120:160, 40:200] = (150, 120, 80)     # lit house front
        reason = A.check_safe(sky_prob(), True, night)
        self.assertIn("too dark", reason)
        self.assertEqual(A.short_reason(reason), "night or dusk")
        self.assertFalse(A.replace_sky(night, exterior=True, prob=sky_prob()).applied)

    def test_skip_leaves_input_untouched(self):
        img = scene()
        before = img.copy()
        A.replace_sky(img, exterior=True, prob=sky_prob(skyline=2))
        self.assertTrue(np.array_equal(img, before))


class BuildingBlockTests(unittest.TestCase):
    def test_blue_sky_is_deep_at_top_and_pale_from_skyline_down(self):
        sky = A.blue_sky(100, 40, skyline_row=50)
        self.assertEqual(sky.shape, (100, 40, 3))
        self.assertEqual(sky.dtype, np.uint8)
        self.assertEqual(tuple(sky[0, 0]), A.SKY_TOP_RGB)
        self.assertEqual(tuple(sky[50, 0]), A.SKY_HORIZON_RGB)
        self.assertEqual(tuple(sky[99, 39]), A.SKY_HORIZON_RGB)
        self.assertTrue(np.all(np.diff(sky[:51, 0].astype(int), axis=0) >= 0))  # brightens steadily

    def test_composite_extremes_are_exact(self):
        img, sky = scene(), A.blue_sky(200, 300, 80)
        self.assertTrue(np.array_equal(A.composite(img, sky, np.zeros((200, 300), np.float32)), img))
        self.assertTrue(np.array_equal(A.composite(img, sky, np.ones((200, 300), np.float32)), sky))

    @staticmethod
    def _as_if_from_small_mask(truth, factor=5):
        """What the pipeline sees: a mask made at low resolution, then scaled up."""
        h, w = truth.shape
        small = cv2.resize(truth, (w // factor, h // factor), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    def test_refinement_keeps_thin_branch_that_the_mask_lost(self):
        img = scene(300, 400, 200)
        truth = sky_prob(300, 400, 200)
        cv2.line(img, (50, 40), (350, 120), (60, 50, 40), 2)   # dark 2 px branch across the sky
        cv2.line(truth, (50, 40), (350, 120), 0, 2)
        upscaled = self._as_if_from_small_mask(truth)
        branch = (truth == 0) & (np.arange(300)[:, None] < 200)
        refined = A.refine_alpha(img, upscaled)
        self.assertGreater(float(upscaled[branch].mean()), 0.3)  # the scaled-up mask paints over it
        self.assertLess(float(refined[branch].mean()), 0.05)     # refinement keeps the branch

    def test_refinement_reduces_error_at_a_roofline(self):
        img = scene(300, 400, 150)
        truth = sky_prob(300, 400, 150)
        upscaled = self._as_if_from_small_mask(truth)
        refined = A.refine_alpha(img, upscaled)
        self.assertLess(float(np.abs(refined - truth).mean()), float(np.abs(upscaled - truth).mean()))

    def test_refinement_adds_no_sky_where_there_is_detail(self):
        """Pure noise is all edges: apart from stray single pixels, nothing may be filled."""
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
        prob = rng.random((120, 160)).astype(np.float32)
        unsure = prob <= A.CONFIDENT_SKY
        self.assertLess(float((A.refine_alpha(img, prob)[unsure] > prob[unsure]).mean()), 0.005)

    @staticmethod
    def _cloudy(cloud_prob=0.8):
        """Blue sky over a brown house, with a soft white cloud the model is only fairly sure of."""
        img = scene(400, 600, 250)
        img[:250] = (70, 130, 200)
        shape = np.zeros((400, 600), np.float32)
        cv2.ellipse(shape, (300, 120), (90, 45), 0, 0, 360, 1, -1)
        soft = cv2.GaussianBlur(shape, (0, 0), 3)[:, :, None]
        img = np.rint(img * (1 - soft) + 245 * soft).astype(np.uint8)
        prob = sky_prob(400, 600, 250)
        prob = prob * (1 - cv2.GaussianBlur(shape, (0, 0), 3) * (1 - cloud_prob))
        return img, prob.astype(np.float32), shape > 0

    def test_cloud_inside_the_sky_is_replaced(self):
        for cloud_prob in (0.6, 0.8, 0.95):
            img, prob, cloud = self._cloudy(cloud_prob)
            result = A.replace_sky(img, True, prob=prob, strength=0)
            self.assertTrue(result.applied, result.reason)
            with_rim = cv2.dilate(cloud.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
            self.assertGreater(float(result.alpha[with_rim].min()), 0.94)   # no outline of old cloud either
            new_sky = A.blue_sky(400, 600, A.horizon_row(result.alpha))
            self.assertLess(float(np.abs(result.image[cloud].astype(int) - new_sky[cloud]).mean()), 4)

    def test_dark_and_orange_clouds_are_replaced_too(self):
        """Storm and sunset clouds: any colour, whole or running out of the top of the photo."""
        for colour in ((60, 65, 75), (235, 130, 70)):
            for top in (False, True):
                img = scene(400, 600, 250)
                img[:250] = (110, 140, 185)
                shape = np.zeros((400, 600), np.float32)
                cv2.ellipse(shape, (300, 0 if top else 120), (90, 45), 0, 0, 360, 1, -1)
                soft = cv2.GaussianBlur(shape, (0, 0), 6)[:, :, None]
                img = np.rint(img * (1 - soft) + np.array(colour) * soft).astype(np.uint8)
                prob = (sky_prob(400, 600, 250) * (1 - 0.08 * soft[:, :, 0])).astype(np.float32)
                with self.subTest(colour=colour, top=top):
                    self.assertGreater(float(A.refine_alpha(img, prob)[:200].min()), 0.94)

    def test_old_sky_beside_a_roof_goes_and_the_roof_stays(self):
        """The model's mask fades out above the roof: that strip of orange sky was the halo."""
        img = scene(400, 600, 250)
        img[:250], img[250:] = (235, 140, 90), (60, 45, 40)
        prob = sky_prob(400, 600, 250)
        prob[232:248], prob[248:] = np.linspace(1, 0, 16, dtype=np.float32)[:, None], 0
        alpha = A.refine_alpha(img, prob)
        self.assertGreater(float(alpha[:247].min()), 0.94)
        self.assertEqual(float(alpha[251:].max()), 0.0)

    def test_hazy_hill_the_colour_of_the_sky_is_not_eaten(self):
        img = scene(400, 600, 250)
        img[:250] = (120, 125, 140)
        noise = cv2.GaussianBlur(np.random.default_rng(0).normal(0, 60, (150, 600)).astype(np.float32), (0, 0), 1.5)
        img[250:] = np.clip(np.array((105, 110, 125)) + noise[:, :, None], 0, 255).astype(np.uint8)
        prob = sky_prob(400, 600, 250)
        prob[245:255] = np.linspace(1, 0, 10, dtype=np.float32)[:, None]
        self.assertLess(float(A.refine_alpha(img, prob)[262:].max()), 0.05)

    def _white_tower(self, wall_prob):
        """The cloudy sky plus a white tower, as white as the cloud, rising from the house into the sky."""
        img, prob, cloud = self._cloudy()
        wall = np.zeros(prob.shape, bool)
        wall[60:, 420:520] = True
        img[wall] = 245
        prob[wall & (prob > 0)] = wall_prob
        return img, prob, wall, cloud

    def test_white_wall_touching_the_sky_is_not_replaced(self):
        img, prob, wall, cloud = self._white_tower(0)
        prob = self._as_if_from_small_mask(prob)                    # soft edges, like the real model's mask
        self.assertGreater(float(prob[wall].max()), 0.3)            # which spill onto the wall
        result = A.replace_sky(img, True, prob=prob, strength=0)
        self.assertTrue(result.applied, result.reason)
        self.assertLess(float(result.alpha[wall].max()), 0.05)
        self.assertLessEqual(int(np.abs(result.image[wall].astype(int) - 245).max()), 8)
        self.assertGreater(float(result.alpha[cloud].mean()), 0.98)  # the cloud beside it still goes

    def test_wall_mistaken_for_sky_is_not_treated_as_a_cloud(self):
        for wall_prob in (0.6, 0.9):
            img, prob, wall, _ = self._white_tower(wall_prob)
            alpha = A.refine_alpha(img, prob)
            self.assertTrue(np.all(alpha[wall] <= prob[wall]))      # never more sky than the model said

    def test_dark_bird_and_white_pole_are_not_clouds(self):
        img, prob, _ = self._cloudy()
        img[100:115, 60:85], prob[100:115, 60:85] = (40, 40, 40), 0.8
        img[40:200, 500:503], prob[40:200, 500:503] = 245, 0.8
        alpha = A.refine_alpha(img, prob)
        self.assertLess(float(alpha[100:115, 60:85].max()), 0.05)
        pale = np.tile(np.array((70, 130, 200), np.uint8), (400, 600, 1))      # a distant, blurry one
        pale[250:] = (90, 60, 40)
        pale[100:112, 60:80] = (45, 85, 130)
        pale = cv2.GaussianBlur(pale, (0, 0), 1)
        prob = sky_prob(400, 600, 250)
        prob[98:114, 58:82] = 0.92
        self.assertLess(float(A.refine_alpha(pale, prob)[102:110, 62:78].max()), 0.05)
        self.assertLess(float(alpha[40:200, 500:503].max()), 0.05)

    def test_frame_edge_fade_is_filled_only_where_it_is_sky(self):
        img, prob = scene(512, 512, 200), sky_prob(512, 512, 200)
        img[:200, 505:] = (90, 60, 40)             # something brown at the right edge
        fade = np.array([.5, .85, .93, .96, .98], np.float32)
        prob[:5] *= fade[:, None]
        prob[:, :5] *= fade
        prob[:, -5:] *= fade[::-1]
        filled = A.fill_frame_edge(img, prob)
        self.assertGreater(float(filled[:200, :505].min()), 0.97)
        np.testing.assert_array_equal(filled[10:200, 505:], prob[10:200, 505:])
        np.testing.assert_array_equal(filled[200:], prob[200:])

    def test_unsure_reason_mentions_trees_only_when_there_is_fine_detail(self):
        img, prob = scene(), sky_prob()
        prob[:80, :150] = 0.55
        self.assertNotIn("trees", A.check_safe(prob, True, img))
        img[:80, :150] = np.random.default_rng(0).integers(0, 256, (80, 150, 1), dtype=np.uint8)
        self.assertIn("unsure around trees (", A.check_safe(prob, True, img))

    def test_lighting_strength_zero_changes_nothing(self):
        img = scene()
        alpha = sky_prob()
        self.assertTrue(np.array_equal(A.match_lighting(img, alpha, A.blue_sky(200, 300, 80), 0), img))

    def test_lighting_moves_house_toward_blue_and_darkens_it(self):
        img = scene()
        alpha = sky_prob()
        out = A.match_lighting(img, alpha, A.blue_sky(200, 300, 80), strength=0.5)
        before = cv2.cvtColor(img[150:, :], cv2.COLOR_RGB2LAB).astype(int)
        after = cv2.cvtColor(out[150:, :], cv2.COLOR_RGB2LAB).astype(int)
        self.assertLess(after[..., 2].mean(), before[..., 2].mean())       # LAB b falls = bluer
        self.assertLess(after[..., 0].mean(), before[..., 0].mean())


class ReplaceSkyTests(unittest.TestCase):
    def test_sky_replaced_and_house_kept_away_from_the_edge(self):
        img = scene()
        result = A.replace_sky(img, exterior=True, prob=sky_prob(), strength=0)
        self.assertTrue(result.applied, result.reason)
        self.assertEqual(result.image.shape, img.shape)
        sky = A.blue_sky(200, 300, A.horizon_row(result.alpha))
        # 10 px from the roof line on either side, the answer is fully determined.
        self.assertLessEqual(int(np.abs(result.image[:70].astype(int) - sky[:70]).max()), 1)
        self.assertTrue(np.array_equal(result.image[90:], img[90:]))

    def test_given_sky_photo_is_used_instead_of_the_gradient(self):
        img = scene()
        photo_sky = np.full((50, 50, 3), (10, 200, 30), np.uint8)
        result = A.replace_sky(img, exterior=True, sky_rgb=photo_sky, prob=sky_prob(), strength=0)
        self.assertTrue(np.array_equal(result.image[10, 10], [10, 200, 30]))


class NightLookTests(unittest.TestCase):
    dark_sky = next(p for p in sky_presets.PRESETS if p.name.startswith("11"))

    def test_the_formula_and_its_two_ends(self):
        img = np.random.default_rng(5).integers(0, 256, (40, 50, 3), np.uint8)
        light = (img / 255) ** 2.2 * (0.10, 0.12, 0.20)
        self.assertLessEqual(int(np.abs(A.darken(img, 1) - light ** (1 / 2.2) * 255).max()), 1)
        np.testing.assert_array_equal(A.darken(img, 0), img)
        steps = [A.darken(img, night).mean() for night in (0, .25, .5, .75, 1)]
        self.assertEqual(steps, sorted(steps, reverse=True))

    def test_the_sky_is_found_on_the_photo_as_it_is(self):
        img, seen = scene(), []
        before = img.copy()
        def look(rgb, model=None):
            seen.append(rgb.copy())
            return sky_prob()
        with patch.object(A, "sky_probability", look):
            result = A.replace_sky(img, True, sky_path=self.dark_sky, chosen=True, night=1, strength=0)
        self.assertTrue(result.applied, result.reason)
        np.testing.assert_array_equal(seen[0], before)
        np.testing.assert_array_equal(img, before)
        self.assertEqual(result.night, 1)
        np.testing.assert_array_equal(result.image[90:], A.darken(img, 1)[90:])
        plain = A.replace_sky(img, True, prob=sky_prob(), sky_path=self.dark_sky, chosen=True, strength=0)
        np.testing.assert_array_equal(result.alpha, plain.alpha)
        np.testing.assert_array_equal(plain.image[90:], img[90:])

    def test_a_night_photo_is_not_darkened(self):
        img = np.full((200, 300, 3), 60, np.uint8)
        img[:80] = (40, 45, 75)
        options = dict(prob=sky_prob(), sky_path=self.dark_sky, chosen=True)
        with_night, without = A.replace_sky(img, True, night=1, **options), A.replace_sky(img, True, **options)
        self.assertTrue(with_night.applied, with_night.reason)
        np.testing.assert_array_equal(with_night.image, without.image)
        self.assertEqual((with_night.night, with_night.warning), (0, A.ALREADY_NIGHT))

    def test_no_bright_line_along_the_roof(self):
        img = scene()
        img[80:82] = (190, 190, 195)                         # a trace of the old sky on the roof's edge
        result = A.replace_sky(img, True, prob=sky_prob(), sky_path=self.dark_sky, chosen=True, night=1)
        self.assertTrue(result.applied, result.reason)
        rows = result.image.mean(axis=(1, 2))
        self.assertLess(rows[80:90].max(), rows[78] + 10)
        self.assertGreater(A.darken(img, 1)[81].mean(), rows[78] + 30)       # it was one


class SaveTests(unittest.TestCase):
    def _fused(self, folder):
        path = Path(folder) / "house_fused.jpg"
        cv2.imwrite(str(path), cv2.cvtColor(scene(), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        return path

    def test_writes_new_full_size_file_and_leaves_original_untouched(self):
        with tempfile.TemporaryDirectory() as d:
            fused = self._fused(d)
            before = fused.read_bytes()
            out = Path(d) / "house_sky.jpg"
            result = A.save_sky_version(fused, out, exterior=True, prob=sky_prob())
            self.assertTrue(result.applied)
            self.assertEqual(cv2.imread(str(out)).shape, (200, 300, 3))
            self.assertEqual(fused.read_bytes(), before)
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()),
                             ["house_fused.jpg", "house_sky.jpg"])  # no temporary file left

    def test_refuses_to_overwrite_inputs_or_bad_formats(self):
        with tempfile.TemporaryDirectory() as d:
            fused = self._fused(d)
            sky = Path(d) / "sky.png"
            cv2.imwrite(str(sky), np.full((20, 20, 3), 200, np.uint8))
            with self.assertRaisesRegex(ValueError, "overwrite"):
                A.save_sky_version(fused, fused, exterior=True, prob=sky_prob())
            with self.assertRaisesRegex(ValueError, "overwrite"):
                A.save_sky_version(fused, sky, exterior=True, sky_path=sky, prob=sky_prob())
            with self.assertRaisesRegex(ValueError, "JPEG or PNG"):
                A.save_sky_version(fused, Path(d) / "out.bmp", exterior=True, prob=sky_prob())

    def test_skip_raises_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            fused = self._fused(d)
            out = Path(d) / "house_sky.jpg"
            with self.assertRaisesRegex(ValueError, "interior"):
                A.save_sky_version(fused, out, exterior=False)
            self.assertFalse(out.exists())

    def test_overlay_tints_only_sky(self):
        img = scene()
        out = A.overlay_mask(img, sky_prob())
        self.assertFalse(np.array_equal(out[:80], img[:80]))
        self.assertTrue(np.array_equal(out[80:], img[80:]))


class PipelineStepTests(unittest.TestCase):
    def _written(self, folder, img):
        path = Path(folder) / "house_fused.jpg"
        cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        return path

    def test_replaced_keeps_untouched_copy_as_nosky(self):
        with tempfile.TemporaryDirectory() as d:
            img = scene()
            out = self._written(d, img)
            before = out.read_bytes()
            result = A.sky_step(img, out, exterior=True, prob=sky_prob())
            self.assertTrue(result.applied)
            nosky = A.nosky_path(out)
            self.assertEqual(nosky.name, "house_fused_nosky.jpg")
            self.assertEqual(nosky.read_bytes(), before)            # untouched version kept byte for byte
            sky_now = cv2.cvtColor(cv2.imread(str(out)), cv2.COLOR_BGR2RGB)
            self.assertGreater(int(sky_now[10, 10, 2]), int(sky_now[10, 10, 0]) + 50)  # top is blue now
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()),
                             ["extras", "house_fused.jpg"])

    def test_skipped_leaves_output_and_removes_stale_nosky(self):
        with tempfile.TemporaryDirectory() as d:
            img = scene()
            out = self._written(d, img)
            before = out.read_bytes()
            A.nosky_path(out).parent.mkdir()
            A.nosky_path(out).write_bytes(b"left over from an earlier run")
            result = A.sky_step(img, out, exterior=False)
            self.assertFalse(result.applied)
            self.assertEqual(out.read_bytes(), before)
            self.assertFalse(A.nosky_path(out).exists())

    def test_rerun_after_replacement_does_not_stack_skies(self):
        """Second run on a fresh write (e.g. a slider change) must keep the new untouched copy."""
        with tempfile.TemporaryDirectory() as d:
            img = scene()
            out = self._written(d, img)
            A.sky_step(img, out, exterior=True, prob=sky_prob())
            out2 = self._written(d, img)                            # pipeline rewrites the output
            fresh = out2.read_bytes()
            A.sky_step(img, out2, exterior=True, prob=sky_prob())
            self.assertEqual(A.nosky_path(out2).read_bytes(), fresh)

    def test_short_reasons(self):
        self.assertEqual(A.short_reason("SceneSense is confident this is an interior"), "interior")
        self.assertEqual(A.short_reason("too little sky (0.0%)"), "no sky")
        self.assertEqual(A.short_reason("sky does not reach the top edge (13%)"), "sky not at top")
        self.assertEqual(A.short_reason("mask is unsure (49% of the sky area)"), "mask unsure (49%)")
        self.assertEqual(A.short_reason("mask is unsure around trees (51% of the sky area)"),
                         "mask unsure around trees (51%)")
        self.assertEqual(A.short_reason("SceneSense is not sure this is outdoors"), "scene unsure")


class ModelTests(unittest.TestCase):
    """Uses the committed checkpoints; CPU, about a second each."""

    def test_default_model_is_v2_and_differs_from_v1(self):
        self.assertEqual(A.DEFAULT_CHECKPOINT, A.V2_CHECKPOINT)
        v1 = A.load_model(A.V1_CHECKPOINT).state_dict()
        v2 = A.load_model(A.V2_CHECKPOINT).state_dict()
        self.assertEqual(list(v1), list(v2))  # same network, different weights
        self.assertFalse(all(np.array_equal(v1[k].numpy(), v2[k].numpy()) for k in v1))

    def test_probability_map_matches_image_size_and_range(self):
        img = scene(240, 320, 100)
        prob = A.sky_probability(img)
        self.assertEqual(prob.shape, (240, 320))
        self.assertEqual(prob.dtype, np.float32)
        self.assertGreaterEqual(float(prob.min()), 0.0)
        self.assertLessEqual(float(prob.max()), 1.0)

    def test_pt_state_dict_gives_same_result_as_torchscript(self):
        """The path v2 will take: a plain weights file instead of TorchScript."""
        import torch

        img = scene(240, 320, 100)
        ts_prob = A.sky_probability(img, A.load_model(A.V1_CHECKPOINT))
        with tempfile.TemporaryDirectory() as d:
            pt = Path(d) / "best.pt"
            torch.save({"model": A.load_model(A.V1_CHECKPOINT).state_dict()}, pt)
            pt_prob = A.sky_probability(img, A.load_model(pt))
        self.assertTrue(np.array_equal(ts_prob, pt_prob))


if __name__ == "__main__":
    unittest.main()
