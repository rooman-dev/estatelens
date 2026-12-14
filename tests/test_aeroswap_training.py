"""AeroSwap training options: haze, sky swap, edge-weighted loss, starting weights. Small synthetic data."""

import argparse
import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from models import train_aeroswap as T


def sky_top(height=64, width=64, sky_rows=24):
    mask = torch.zeros(1, height, width)
    mask[:, :sky_rows] = 1
    image = torch.full((3, height, width), 0.2)
    image[:, :sky_rows] = torch.tensor([0.4, 0.6, 0.9]).view(3, 1, 1)
    return image, mask


class HazeTests(unittest.TestCase):
    def test_haze_lifts_dark_pixels_most_at_the_top_and_stays_in_range(self):
        image = torch.zeros(3, 40, 40)
        hazy = T.add_haze(image, 0.6, torch.tensor([0.9, 0.9, 0.95]))
        self.assertGreater(hazy[:, 0].mean(), hazy[:, -1].mean())
        self.assertGreater(hazy[:, -1].mean(), 0)                       # some haze everywhere
        self.assertTrue(((hazy >= 0) & (hazy <= 1)).all())

    def test_transform_never_changes_the_mask(self):
        image, mask = sky_top()
        torch.manual_seed(0)
        transform = T.TrainTransform(haze=1.0, sky_swap=1.0, skies=[torch.rand(3, 10, 30)])
        for _ in range(20):
            _, out = transform(image.clone(), mask.clone())
            self.assertTrue(torch.equal(out, mask) or torch.equal(out, mask.flip(-1)))


class SkySwapTests(unittest.TestCase):
    def test_only_sky_pixels_change_and_deep_sky_is_the_new_sky(self):
        image, mask = sky_top()
        new_sky = torch.full((3, 8, 8), 0.7)
        out = T.swap_sky(image, mask, new_sky, feather=2)
        self.assertTrue(torch.equal(out[:, 24:], image[:, 24:]))        # ground: untouched
        self.assertTrue(torch.allclose(out[:, :20, 3:-3], torch.full((3, 20, 58), 0.7)))
        edge_row = out[:, 23].mean()                                    # last sky row: blended
        self.assertTrue(0.2 < edge_row < 0.7)

    def test_sky_crops_take_the_all_sky_top_block(self):
        image, mask = sky_top(sky_rows=50)
        crops = T.sky_crops([(image, mask)], count=5, seed=0, min_rows=48)
        self.assertEqual(len(crops), 1)
        self.assertEqual(tuple(crops[0].shape), (3, 50, 64))
        self.assertEqual(T.sky_crops([sky_top(sky_rows=10)], count=5, seed=0, min_rows=48), [])
        self.assertEqual(T.sky_crops([sky_top(sky_rows=6)], count=5, seed=0), [])   # default: 64 // 8 = 8 rows


class EdgeLossTests(unittest.TestCase):
    def test_edge_band_marks_only_pixels_near_the_edge(self):
        _, mask = sky_top()
        band = T.edge_band(mask[None], radius=3)[0, 0]
        self.assertEqual(band[24].max().item(), 1)
        self.assertEqual(band[0].max().item(), 0)
        self.assertEqual(band[-1].max().item(), 0)

    def test_off_means_exactly_the_old_loss(self):
        torch.manual_seed(0)
        logits, target = torch.randn(2, 1, 32, 32), (torch.rand(2, 1, 32, 32) > 0.5).float()
        p = torch.sigmoid(logits)
        dice = (2 * (p * target).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
        old = F.binary_cross_entropy_with_logits(logits, target) + (1 - dice).mean()
        self.assertEqual(T.segmentation_loss(logits, target).item(), old.item())

    def test_mistakes_at_the_edge_cost_more_than_the_same_mistakes_far_away(self):
        _, mask = sky_top()
        target = mask[None]
        good = target * 8 - 4                                            # confident and right everywhere
        at_edge, far = good.clone(), good.clone()
        at_edge[..., 22:24, :] = -4                                      # 2 sky rows next to the edge wrong
        far[..., 0:2, :] = -4                                            # 2 sky rows at the top wrong
        plain = T.segmentation_loss(at_edge, target), T.segmentation_loss(far, target)
        self.assertAlmostEqual(plain[0].item(), plain[1].item(), places=5)
        weighted = T.segmentation_loss(at_edge, target, 4.0), T.segmentation_loss(far, target, 4.0)
        self.assertGreater(weighted[0].item(), weighted[1].item())


class EvalOptionTests(unittest.TestCase):
    def test_flip_averages_photo_and_mirror(self):
        from eval.aeroswap_eval import with_flip
        ramp = torch.linspace(0, 1, 8).view(1, 1, 1, 8).expand(2, 1, 4, 8)
        self.assertTrue(torch.allclose(with_flip(lambda b: ramp)(torch.zeros(2, 3, 4, 8)), torch.full_like(ramp, 0.5)))
        image = torch.rand(2, 3, 4, 8)
        self.assertTrue(torch.allclose(with_flip(lambda b: b[:, :1])(image), image[:, :1]))

    def test_boundary_uses_each_photos_own_mask_under_one_camera(self):
        """Two photos, one camera number, different skies: a perfect prediction must score 1."""
        from eval.aeroswap_eval import evaluate
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "test" / "images").mkdir(parents=True)
            (root / "test" / "masks").mkdir(parents=True)
            masks = {}
            with open(root / "test.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["camera", "image", "mask", "hour", "night"])
                writer.writeheader()
                for i, rows in enumerate((20, 44)):
                    mask = np.zeros((64, 64), np.uint8)
                    mask[:rows] = 255
                    image = np.zeros((64, 64, 3), np.uint8)
                    image[:rows] = 255                                    # the photo encodes its own mask
                    cv2.imwrite(str(root / "test" / "images" / f"{i}.png"), image)
                    cv2.imwrite(str(root / "test" / "masks" / f"{i}.png"), mask)
                    writer.writerow({"camera": "1", "image": f"{i}.png", "mask": f"{i}.png", "hour": 12, "night": 0})
            report = evaluate(lambda b: b[:, :1], root, "test", batch_size=2)
            self.assertAlmostEqual(report.pooled["sky_boundary_iou"], 1.0)
            self.assertAlmostEqual(report.pooled["miou"], 1.0)

    def test_pt_checkpoint_loads_like_the_app(self):
        from eval.aeroswap_eval import load_checkpoint
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.pt"
            torch.manual_seed(0)
            torch.save({"model": T.AeroSwapNet(pretrained=False).state_dict()}, path)
            batch = torch.rand(1, 3, 64, 64)
            with torch.no_grad():
                out = load_checkpoint(path)(batch)
            self.assertEqual(tuple(out.shape), (1, 1, 64, 64))
            self.assertTrue(((out >= 0) & (out <= 1)).all())


class SmokeTrainingTests(unittest.TestCase):
    def test_one_step_with_every_option_and_init(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "data"
            rng = np.random.default_rng(0)
            for split in ("train", "val"):
                (root / split / "images").mkdir(parents=True)
                (root / split / "masks").mkdir(parents=True)
                with open(root / f"{split}.csv", "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=["image", "mask", "camera"])
                    writer.writeheader()
                    for i in range(3):
                        mask = np.zeros((64, 64), np.uint8)
                        mask[:30 + i] = 255
                        cv2.imwrite(str(root / split / "images" / f"{i}.png"),
                                    rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
                        cv2.imwrite(str(root / split / "masks" / f"{i}.png"), mask)
                        writer.writerow({"image": f"{i}.png", "mask": f"{i}.png", "camera": "1"})
            init = Path(d) / "init.pt"
            torch.save({"model": T.AeroSwapNet(pretrained=False).state_dict()}, init)
            args = argparse.Namespace(
                root=root, out=Path(d) / "out", epochs=1, batch_size=2, accumulate=1, lr=1e-3, patience=1,
                workers=0, seed=0, train_per_camera=0, val_per_camera=0, max_steps=1, no_pretrained=True,
                device="cpu", resume=None, init=init, haze=1.0, sky_swap=1.0, sky_crops=5, sky_bank=None,
                edge_weight=4.0)
            T.train(args)
            self.assertTrue((Path(d) / "out" / "best.pt").exists())


if __name__ == "__main__":
    unittest.main()
