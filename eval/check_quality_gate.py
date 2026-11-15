"""Check the input quality gate against damaged copies of one good photo.

Usage (from the repo root):
    python -m eval.check_quality_gate path/to/good_image

Writes a clean copy plus blurred, darkened, overexposed, half-blacked-out and
truncated copies to a temp folder, runs check_image on each, and prints
expected vs actual verdict. Exit code is 1 if any row mismatches.
"""

import argparse
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow direct run

from core.prototype import load_image  # noqa: E402  (replace with processing/chromaraw when it exists)
from processing.quality_gate import check_image  # noqa: E402

JPEG_QUALITY = 95
BLUR_SIGMA_DIVISOR = 200    # Gaussian sigma = long side / this, so blur scales with size
DARKEN_FACTOR = 0.04
OVEREXPOSE_CLIP_PERCENTILE = 50   # gain is chosen so this share of pixels blows out
TRUNCATE_KEEP = 0.6         # share of the file's bytes that survive


def save(folder, name, bgr):
    path = folder / f"{name}.jpg"
    cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return path


def make_cases(good_path, folder):
    """Return [(name, expected_verdict, path)]."""
    rgb = load_image(Path(good_path), half_size=False)
    bgr = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]

    good = save(folder, "good", bgr)

    sigma = max(h, w) / BLUR_SIGMA_DIVISOR
    blurred = save(folder, "blurred", cv2.GaussianBlur(bgr, (0, 0), sigma))

    scaled = bgr.astype(np.float32)
    darkened = save(folder, "darkened",
                    np.clip(scaled * DARKEN_FACTOR, 0, 255).astype(np.uint8))
    # A fixed gain does not blow out a dark photo, so the gain is set from the
    # image: the pixel at the chosen percentile is pushed to 255.
    level = max(float(np.percentile(scaled, OVEREXPOSE_CLIP_PERCENTILE)), 1.0)
    overexposed = save(folder, "overexposed",
                       np.clip(scaled * (255.0 / level), 0, 255).astype(np.uint8))

    half = bgr.copy()
    half[h // 2:] = 0
    half_black = save(folder, "half_black", half)

    data = good.read_bytes()
    truncated = folder / "truncated.jpg"
    truncated.write_bytes(data[:int(len(data) * TRUNCATE_KEEP)])

    return [
        ("good", "ok", good),
        ("blurred", "reject", blurred),
        ("darkened", "warn", darkened),
        ("overexposed", "warn", overexposed),
        ("half_black", "reject", half_black),
        ("truncated", "reject", truncated),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", help="path to one good, sharp, well-exposed photo")
    args = parser.parse_args()

    failures = 0
    with tempfile.TemporaryDirectory(prefix="quality_gate_") as tmp:
        cases = make_cases(args.image, Path(tmp))
        print(f"{'case':<12} {'expected':<9} {'actual':<9} {'pass':<5} reasons")
        print("-" * 78)
        for name, expected, path in cases:
            result = check_image(path)
            ok = result["verdict"] == expected
            failures += not ok
            reasons = "; ".join(result["reasons"]) or "-"
            print(f"{name:<12} {expected:<9} {result['verdict']:<9} "
                  f"{'yes' if ok else 'NO':<5} {reasons}")
    print("-" * 78)
    print(f"{len(cases) - failures}/{len(cases)} cases match")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
