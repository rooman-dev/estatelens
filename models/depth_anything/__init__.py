"""Depth Anything V2 (Small): the network that estimates how near each part of a photo is.

By Lihe Yang, Bingyi Kang, Zilong Huang, Zhen Zhao, Xiaogang Xu, Jiashi Feng and Hengshuang Zhao,
*Depth Anything V2*, NeurIPS 2024, github.com/DepthAnything/Depth-Anything-V2 (commit a561b849), with the
DINOv2 image encoder of Meta Platforms, Inc. Apache License 2.0: see LICENSE in this folder.

Changed by EstateLens: only what running the Small model needs is kept (no training code, no other sizes, no
optional xFormers), and attention uses PyTorch's own function. The answers are the same.
"""
