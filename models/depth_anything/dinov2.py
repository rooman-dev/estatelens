# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in this folder.
#
# References:
#   https://github.com/facebookresearch/dino/blob/main/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/models/vision_transformer.py
#
# Changed by EstateLens: dinov2.py and dinov2_layers/ of Depth Anything V2 in one file, ViT-S/14 only, no training.
"""The DINOv2 image encoder, ViT-S/14."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

PATCH = 14
WIDTH, DEPTH, HEADS = 384, 12, 6
TRAINED_AT = 518                    # px: the photo size the place of each patch was learned for
OFFSET = 0.1                        # the original's guard against rounding when that is resized


class PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, WIDTH, kernel_size=PATCH, stride=PATCH)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(WIDTH, WIDTH * 3)
        self.proj = nn.Linear(WIDTH, WIDTH)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, HEADS, c // HEADS).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c))


class LayerScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(WIDTH))

    def forward(self, x):
        return x * self.gamma


class Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(WIDTH, WIDTH * 4)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(WIDTH * 4, WIDTH)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH, eps=1e-6)
        self.attn = Attention()
        self.ls1 = LayerScale()
        self.norm2 = nn.LayerNorm(WIDTH, eps=1e-6)
        self.mlp = Mlp()
        self.ls2 = LayerScale()

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class DinoVisionTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, WIDTH))
        self.pos_embed = nn.Parameter(torch.zeros(1, (TRAINED_AT // PATCH) ** 2 + 1, WIDTH))
        self.mask_token = nn.Parameter(torch.zeros(1, WIDTH))       # only used in training; it is in the weights
        self.blocks = nn.ModuleList([Block() for _ in range(DEPTH)])
        self.norm = nn.LayerNorm(WIDTH, eps=1e-6)

    def places(self, rows, columns):
        """The learned place of each patch, resized to this photo's grid."""
        side = int(math.sqrt(self.pos_embed.shape[1] - 1))
        if rows == columns == side:
            return self.pos_embed
        patches = F.interpolate(self.pos_embed[:, 1:].reshape(1, side, side, WIDTH).permute(0, 3, 1, 2),
                                scale_factor=((rows + OFFSET) / side, (columns + OFFSET) / side), mode="bicubic")
        assert patches.shape[-2:] == (rows, columns)
        return torch.cat((self.pos_embed[:, :1], patches.permute(0, 2, 3, 1).view(1, -1, WIDTH)), dim=1)

    def get_intermediate_layers(self, x, wanted):
        """The patch features after each of the `wanted` blocks."""
        rows, columns = x.shape[-2] // PATCH, x.shape[-1] // PATCH
        x = self.patch_embed(x)
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1) + self.places(rows, columns)
        found = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i in wanted:
                found.append(self.norm(x)[:, 1:])
        return found
