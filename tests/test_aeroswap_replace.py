"""AeroSwap sky replacement (processing/aeroswap.py): known inputs, known outputs."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from processing import aeroswap as A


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

    def test_unsure_scene_with_real_sky_is_replaced(self):
        """SceneSense unsure (None): the sky checks decide, and this sky is real."""
        result = A.replace_sky(scene(), exterior=None, prob=sky_prob())
        self.assertTrue(result.applied, result.reason)

    def test_unsure_scene_without_sky_is_left_alone(self):
        self.assertIn("too little sky", A.replace_sky(scene(), exterior=None, prob=sky_prob(skyline=2)).reason)
        room = np.empty((200, 300, 3), np.uint8)
        room[:80], room[80:] = (90, 85, 80), (170, 160, 150)   # dim ceiling masked as sky
        self.assertIn("not brighter", A.replace_sky(room, exterior=None, prob=sky_prob()).reason)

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
        reason = A.check_safe(sky_prob(), True, night)
        self.assertIn("too dark", reason)
        self.assertEqual(A.short_reason(reason), "night or dusk")
        self.assertFalse(A.replace_sky(night, exterior=None, prob=sky_prob()).applied)

    def test_dark_region_marked_as_sky_is_rejected(self):
        """A confident mask over a ceiling: darker than the room below, so not sky."""
        room = np.empty((200, 300, 3), np.uint8)
        room[:80] = (90, 85, 80)      # dim ceiling, wrongly masked as sky
        room[80:] = (170, 160, 150)   # brighter walls and floor
        reason = A.check_safe(sky_prob(), True, room)
        self.assertIn("not brighter", reason)
        self.assertFalse(A.replace_sky(room, exterior=True, prob=sky_prob()).applied)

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

    def test_refinement_never_adds_sky(self):
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
        prob = rng.random((120, 160)).astype(np.float32)
        self.assertTrue(np.all(A.refine_alpha(img, prob) <= prob))

    def test_lighting_strength_zero_changes_nothing(self):
        img = scene()
        alpha = sky_prob()
        self.assertTrue(np.array_equal(A.match_lighting(img, alpha, A.blue_sky(200, 300, 80), 0), img))

    def test_lighting_moves_house_toward_blue_and_leaves_brightness(self):
        img = scene()
        alpha = sky_prob()
        out = A.match_lighting(img, alpha, A.blue_sky(200, 300, 80), strength=0.5)
        before = cv2.cvtColor(img[150:, :], cv2.COLOR_RGB2LAB).astype(int)
        after = cv2.cvtColor(out[150:, :], cv2.COLOR_RGB2LAB).astype(int)
        self.assertLess(after[..., 2].mean(), before[..., 2].mean())       # LAB b falls = bluer
        self.assertLessEqual(abs(after[..., 0].mean() - before[..., 0].mean()), 1.0)  # L kept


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
            result = A.sky_step(img, out, exterior=None, prob=sky_prob())
            self.assertTrue(result.applied)
            nosky = A.nosky_path(out)
            self.assertEqual(nosky.name, "house_fused_nosky.jpg")
            self.assertEqual(nosky.read_bytes(), before)            # untouched version kept byte for byte
            sky_now = cv2.cvtColor(cv2.imread(str(out)), cv2.COLOR_BGR2RGB)
            self.assertGreater(int(sky_now[10, 10, 2]), int(sky_now[10, 10, 0]) + 50)  # top is blue now
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()),
                             ["house_fused.jpg", "house_fused_nosky.jpg"])

    def test_skipped_leaves_output_and_removes_stale_nosky(self):
        with tempfile.TemporaryDirectory() as d:
            img = scene()
            out = self._written(d, img)
            before = out.read_bytes()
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
            A.sky_step(img, out, exterior=None, prob=sky_prob())
            out2 = self._written(d, img)                            # pipeline rewrites the output
            fresh = out2.read_bytes()
            A.sky_step(img, out2, exterior=None, prob=sky_prob())
            self.assertEqual(A.nosky_path(out2).read_bytes(), fresh)

    def test_short_reasons(self):
        self.assertEqual(A.short_reason("SceneSense is confident this is an interior"), "interior")
        self.assertEqual(A.short_reason("too little sky (0.0%)"), "no sky")
        self.assertEqual(A.short_reason("sky does not reach the top edge (13%)"), "sky not at top")
        self.assertEqual(A.short_reason("mask is unsure (49% of the sky area)"), "unsure mask")
        self.assertEqual(A.short_reason("masked 'sky' is not brighter than the scene"), "dark 'sky'")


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
