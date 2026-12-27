# From Depth Anything V2 (github.com/DepthAnything/Depth-Anything-V2), Apache License 2.0: see LICENSE.
# Changed by EstateLens: dpt.py and util/blocks.py in one file, for the Small model only.
"""Depth Anything V2 Small: the DINOv2 encoder and the head that turns its features into a depth map."""

import torch.nn as nn
import torch.nn.functional as F

from models.depth_anything.dinov2 import PATCH, WIDTH, DinoVisionTransformer

FEATURES = 64
OUT_CHANNELS = (48, 96, 192, 384)
LAYERS = (2, 5, 8, 11)              # the encoder blocks the head looks at


class ResidualConvUnit(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(FEATURES, FEATURES, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(FEATURES, FEATURES, kernel_size=3, padding=1)

    def forward(self, x):
        return self.conv2(F.relu(self.conv1(F.relu(x)))) + x


class FeatureFusionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.out_conv = nn.Conv2d(FEATURES, FEATURES, kernel_size=1)
        self.resConfUnit1 = ResidualConvUnit()
        self.resConfUnit2 = ResidualConvUnit()

    def forward(self, x, finer=None, size=None):
        if finer is not None:
            x = x + self.resConfUnit1(finer)
        x = self.resConfUnit2(x)
        size = size or [2 * n for n in x.shape[2:]]
        return self.out_conv(F.interpolate(x, size=size, mode="bilinear", align_corners=True))


class DPTHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.projects = nn.ModuleList([nn.Conv2d(WIDTH, channels, kernel_size=1) for channels in OUT_CHANNELS])
        first, second, _third, last = OUT_CHANNELS
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(first, first, kernel_size=4, stride=4),
            nn.ConvTranspose2d(second, second, kernel_size=2, stride=2),
            nn.Identity(),
            nn.Conv2d(last, last, kernel_size=3, stride=2, padding=1)])
        self.scratch = nn.Module()
        for n, channels in enumerate(OUT_CHANNELS, 1):
            setattr(self.scratch, f"layer{n}_rn", nn.Conv2d(channels, FEATURES, kernel_size=3, padding=1, bias=False))
            setattr(self.scratch, f"refinenet{n}", FeatureFusionBlock())
        self.scratch.output_conv1 = nn.Conv2d(FEATURES, FEATURES // 2, kernel_size=3, padding=1)
        self.scratch.output_conv2 = nn.Sequential(
            nn.Conv2d(FEATURES // 2, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 1, kernel_size=1), nn.ReLU())

    def forward(self, features, rows, columns):
        net = self.scratch
        one, two, three, four = (
            getattr(net, f"layer{n}_rn")(resize(project(x.permute(0, 2, 1).reshape(x.shape[0], WIDTH, rows, columns))))
            for n, (x, project, resize) in enumerate(zip(features, self.projects, self.resize_layers), 1))
        path = net.refinenet4(four, size=three.shape[2:])
        path = net.refinenet3(path, three, size=two.shape[2:])
        path = net.refinenet2(path, two, size=one.shape[2:])
        out = net.output_conv1(net.refinenet1(path, one))
        return net.output_conv2(F.interpolate(out, (rows * PATCH, columns * PATCH), mode="bilinear", align_corners=True))


class DepthAnythingV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.pretrained = DinoVisionTransformer()
        self.depth_head = DPTHead()

    def forward(self, x):
        """Normalised RGB, both sides a multiple of 14 px -> depth map of that size, larger is nearer."""
        rows, columns = x.shape[-2] // PATCH, x.shape[-1] // PATCH
        return self.depth_head(self.pretrained.get_intermediate_layers(x, LAYERS), rows, columns).squeeze(1)
