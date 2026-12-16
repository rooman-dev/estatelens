"""Rough DRAFT sky masks for a person to correct, never answers in their own right.

    python -m eval.draft_sky_masks data/exteriors/photos data/exteriors/drafts

The hand-checked masks in data/exteriors/masks are the answer key AeroSwap is scored against,
so the drafts must not come from AeroSwap or any other trained network: their mistakes would
then score as correct. This uses only simple image rules:

    sky is smooth (little texture), bright, bluish or pale grey, and touches the top edge.

Every draft must be opened next to its photo and fixed by a person before it goes into masks/.
Also writes preview.jpg: every photo with its draft sky tinted red, to see which need work.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

EDGE_MAX = 14.0          # gradient magnitude (0-255 scale) still counted as smooth
MIN_BRIGHT = 120         # HSV value
BLUE_HUE = (85, 135)     # OpenCV hue range (0-180) for blue skies
GREY_SAT_MAX = 45        # pale grey or white overcast skies
MIN_AREA = 0.005         # sky regions smaller than this share of the image are dropped
MAX_HOLE = 0.02          # holes inside the sky smaller than this (clouds, birds) are filled


def read(path):
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"cannot read {path}")
    return image


def draft(bgr):
    """-> uint8 mask, 255 = sky, 0 = everything else."""
    h, w = bgr.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (0, 0), 1.0).astype(np.float32)
    edges = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)) / 4
    hue, sat, val = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    blue = (hue >= BLUE_HUE[0]) & (hue <= BLUE_HUE[1])
    pale = sat <= GREY_SAT_MAX
    candidate = (edges < EDGE_MAX) & (val >= MIN_BRIGHT) & (blue | pale)
    candidate = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=4)
    keep = np.zeros(count, bool)
    for i in range(1, count):
        touches_top = stats[i, cv2.CC_STAT_TOP] <= 1
        keep[i] = touches_top and stats[i, cv2.CC_STAT_AREA] >= MIN_AREA * h * w
    sky = keep[labels].astype(np.uint8)

    # Small holes completely surrounded by sky: clouds, birds, a wire.
    holes_n, holes, hole_stats, _ = cv2.connectedComponentsWithStats(1 - sky, connectivity=4)
    for i in range(1, holes_n):
        x, y, bw, bh, area = hole_stats[i]
        enclosed = x > 0 and y > 0 and x + bw < w and y + bh < h
        if enclosed and area <= MAX_HOLE * h * w:
            sky[holes == i] = 1
    return sky * 255


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photos", type=Path)
    parser.add_argument("drafts", type=Path)
    args = parser.parse_args()
    args.drafts.mkdir(parents=True, exist_ok=True)
    tiles = []
    for path in sorted(p for p in args.photos.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")):
        bgr = read(path)
        mask = draft(bgr)
        ok, png = cv2.imencode(".png", mask)
        png.tofile(str(args.drafts / f"{path.stem}.png"))
        tint = bgr.copy()
        tint[mask > 0] = (0.45 * tint[mask > 0] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
        tile = cv2.resize(tint, (256, 256))
        cv2.putText(tile, str(len(tiles) + 1), (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
        cv2.putText(tile, str(len(tiles) + 1), (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        tiles.append(tile)
        print(f"{len(tiles):2d}  {path.name}: sky {np.mean(mask > 0):.0%}")
    rows = [np.hstack(tiles[i:i + 6] + [np.zeros_like(tiles[0])] * (6 - len(tiles[i:i + 6])))
            for i in range(0, len(tiles), 6)]
    ok, jpg = cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    jpg.tofile(str(args.drafts / "preview.jpg"))


if __name__ == "__main__":
    main()
