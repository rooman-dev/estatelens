"""Turn the house-room part of MIT Indoor-67 into SceneSense room data (same format as data/ade_subset).

    python -m models.prepare_indoor67 data/datasets/indoor67

The folder holds Images/<category>/<file> for the categories in NAMES, and MIT's official
TestImages.txt (https://web.mit.edu/torralba/www/indoor.html). Photos in that list are
"test" and are never trained on; every other photo of those categories is "train".
Writes prepared/<image id>.jpg and prepared/indoor.txt ("image_id category split").

Only rooms found in houses are used; offices, shops, restaurants and the like are left out
because a property shoot does not show them. Names are written the ADE20K way, so
models/train_scenesense.py labels them with the same rules as ADE20K and Places365.

MIT Indoor-67: Quattoni and Torralba, Recognizing Indoor Scenes, CVPR 2009 (research use).
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

NAMES = {"kitchen": "kitchen", "bathroom": "bathroom", "bedroom": "bedroom", "livingroom": "living_room",
         "children_room": "childs_room", "nursery": "nursery", "dining_room": "dining_room", "closet": "closet",
         "corridor": "corridor", "stairscase": "staircase", "pantry": "pantry", "garage": "garage_indoor",
         "gameroom": "recreation_room"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    out = args.folder / "prepared"
    out.mkdir(exist_ok=True)
    test = {line.strip() for line in (args.folder / "TestImages.txt").read_text().splitlines() if line.strip()}

    lines, unreadable, counts = [], [], {}
    for folder, category in sorted(NAMES.items()):
        for k, path in enumerate(sorted((args.folder / "Images" / folder).iterdir())):
            image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                unreadable.append(path.name)
                continue
            split = "test" if f"{folder}/{path.name}" in test else "train"
            image_id = f"Indoor67_{folder}_{k:04d}"
            cv2.imwrite(str(out / f"{image_id}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            lines.append(f"{image_id} {category} {split}")
            counts[split] = counts.get(split, 0) + 1
    (out / "indoor.txt").write_text("\n".join(lines) + "\n")
    print(f"{len(NAMES)} categories, {len(lines)} photos ({counts}); unreadable: {unreadable}")


if __name__ == "__main__":
    main()
