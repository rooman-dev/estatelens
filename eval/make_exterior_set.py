"""Turn hand-labelled house exteriors into an AeroSwap test set (the format eval/aeroswap_eval.py reads).

    python -m eval.make_exterior_set data/exteriors/photos data/exteriors/masks data/exteriors/set

photos/  the exterior photos (JPEG/PNG; e.g. fused results from your shoots, or public photos)
masks/   one mask per photo with the SAME file stem, painted by a person:
         white = sky, black = everything else (any paint tool, GIMP, or CVAT/Labelme exported as PNG)
         Trees against the sky: paint only clear gaps as sky; leave fine branches black.

Writes set/test.csv, set/test/images and set/test/masks at 512x512 (as AeroSwap sees them).
Each photo gets its own "camera" number, so results can be read per photo. Score with:

    python -m eval.aeroswap_eval --root data/exteriors/set --checkpoint models/checkpoints/aeroswap_ade_v2.pt

Privacy: keep everything under data/ (gitignored). Photos from shoots can hold GPS and people.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

SIZE = 512
EXTENSIONS = (".jpg", ".jpeg", ".png")


def read(path, flags):
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), flags)      # works on non-ASCII Windows paths
    if image is None:
        raise SystemExit(f"cannot read {path}")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photos", type=Path)
    parser.add_argument("masks", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    masks = {p.stem: p for p in args.masks.iterdir() if p.suffix.lower() in EXTENSIONS}
    photos = sorted(p for p in args.photos.iterdir() if p.suffix.lower() in EXTENSIONS)
    missing = [p.name for p in photos if p.stem not in masks]
    if missing:
        raise SystemExit(f"no mask for: {missing}")
    for sub in ("images", "masks"):
        (args.out / "test" / sub).mkdir(parents=True, exist_ok=True)

    rows, problems = [], []
    for number, photo in enumerate(photos, 1):
        image = read(photo, cv2.IMREAD_COLOR)
        mask = read(masks[photo.stem], cv2.IMREAD_GRAYSCALE)
        if mask.shape != image.shape[:2]:
            problems.append(f"{photo.name}: mask {mask.shape[::-1]} vs photo {image.shape[1::-1]}")
            continue
        grey = ((mask > 20) & (mask < 235)).mean()
        if grey > 0.01:
            problems.append(f"{photo.name}: {grey:.1%} of the mask is neither black nor white")
        sky = (mask > 127).astype(np.uint8) * 255
        name = f"ext_{number:03d}"
        cv2.imwrite(str(args.out / "test" / "images" / f"{name}.jpg"),
                    cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(args.out / "test" / "masks" / f"{name}.png"),
                    cv2.resize(sky, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST))
        rows.append({"camera": str(number), "image": f"{name}.jpg", "mask": f"{name}.png", "hour": 12, "night": 0,
                     "source": photo.name})
        print(f"{name}  {photo.name}  sky {(sky > 0).mean():.1%}")

    with open(args.out / "test.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["camera", "image", "mask", "hour", "night", "source"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} photos written to {args.out}")
    for problem in problems:
        print("CHECK:", problem)


if __name__ == "__main__":
    main()
