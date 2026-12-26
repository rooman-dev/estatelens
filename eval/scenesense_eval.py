"""Score SceneSense checkpoints on photos they were not trained on, the way the app decides.

    python -m eval.scenesense_eval models/checkpoints/scenesense_v1.pt models/checkpoints/scenesense_v2.pt

Test sets (each only scored, never trained on or used for a choice):
  * ADE20K validation photos (data/ade_subset, split "val"): the 335 the v1 numbers came from.
  * Places365 held-out photos (data/datasets/places365/prepared, split "test"): 30 per category.
  * MIT Indoor-67 official test photos of house rooms (data/datasets/indoor67/prepared, split "test").

Scoring copies the earlier ADE script: the scene verdict is AeroSwap's scene_verdict
(exterior / interior / unsure, at the app's thresholds), and room type is scored on kitchen,
bathroom, bedroom, living room and child's room photos as right / wrong / "other" (no answer).

Leak check: ADE20K partly reused photos from the same sources as Places365, so a test photo
may also sit in a training set. Every test photo is compared with every training photo
(cosine similarity of the frozen network's 576 numbers); pairs at or above DUPLICATE_COS
are listed and those test photos are left out of the scores. LEFT_OUT lists more photos to skip,
found with image hashes and detail matching and confirmed by eye (docs/TESTING.md, 26 December 2026).
"""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import models.scenesense_net as N
from models.train_scenesense import INTERIOR, load_rows
from processing import scenesense as S

ROOT = Path(__file__).resolve().parents[1]
ADE = ROOT / "data" / "ade_subset"
PLACES = ROOT / "data" / "datasets" / "places365" / "prepared"
INDOOR = ROOT / "data" / "datasets" / "indoor67" / "prepared"
ROOM = {"kitchen": "kitchen", "bathroom": "bathroom", "bedroom": "bedroom-living",
        "living_room": "bedroom-living", "childs_room": "bedroom-living"}
DUPLICATE_COS = 0.95
LEFT_OUT = Path(__file__).resolve().parent / "scenesense_left_out.txt"     # "test photo, reason" per line


def verdict(p_exterior):
    """aeroswap.scene_verdict, from a probability: True / False / None (unsure)."""
    exterior, confidence, _ = S.scene_decision(p_exterior)
    if exterior:
        return True
    return False if confidence >= 0.5 else None


def embeddings(backbone, folder, rows):
    out = []
    for image_id, _ in rows:
        out.append(N.embed(backbone, N.to_input(cv2.imread(str(folder / f"{image_id}.jpg")))[None])[0])
    out = np.array(out)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def leaks(test_sets, train_sets):
    """-> {test image id: (train image id, cosine)} for near-duplicates."""
    backbone = N.build_backbone(pretrained=True)
    train_ids, train_x = [], []
    for folder, rows in train_sets:
        train_ids += [i for i, _ in rows]
        train_x.append(embeddings(backbone, folder, rows))
    train_x = np.concatenate(train_x)
    found = {}
    for folder, rows in test_sets:
        sims = embeddings(backbone, folder, rows) @ train_x.T
        best = sims.argmax(1)
        for k, (image_id, _) in enumerate(rows):
            if sims[k, best[k]] >= DUPLICATE_COS:
                found[image_id] = (train_ids[best[k]], float(sims[k, best[k]]))
    return found


def left_out():
    """-> ids of the test photos that show the same picture or place as a photo a network learned from."""
    lines = LEFT_OUT.read_text(encoding="utf-8").splitlines()
    return {line.split()[0] for line in lines if line.strip() and not line.startswith("#")}


def score(checkpoint, folder, rows, skip):
    scene, room = Counter(), Counter()
    for image_id, category in rows:
        if image_id in skip:
            continue
        image = S._prepare(cv2.imread(str(folder / f"{image_id}.jpg")))
        answer = N.scene_probabilities(image, checkpoint=checkpoint)
        p_exterior, rooms = (None, {}) if answer is None else answer
        v = verdict(p_exterior)
        truth = "in" if category in INTERIOR else "out"
        scene["unsure" if v is None else ("right" if v == (truth == "out") else "wrong")] += 1
        if category in ROOM:
            label = S.room_decision(p_exterior, rooms)[0]
            room["right" if label == ROOM[category] else ("other" if label == "other" else "wrong")] += 1
    return scene, room


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    args = parser.parse_args()

    test_sets = [("ADE20K val", ADE, load_rows(ADE, "val"))]
    train_sets = [(ADE, load_rows(ADE, "train"))]
    if (PLACES / "places.txt").exists():
        test_sets.append(("Places365 test", PLACES, load_rows(PLACES, "test")))
        train_sets.append((PLACES, load_rows(PLACES, "train")))
    if (INDOOR / "indoor.txt").exists():
        test_sets.append(("Indoor-67 official test", INDOOR, load_rows(INDOOR, "test")))
        train_sets.append((INDOOR, load_rows(INDOOR, "train")))

    found = leaks([(f, r) for _, f, r in test_sets], train_sets)
    print(f"near-duplicates (cos >= {DUPLICATE_COS}) between test and training photos: {len(found)}")
    for test_id, (train_id, cos) in sorted(found.items()):
        print(f"  {test_id} ~ {train_id} ({cos:.3f})  left out")

    listed = left_out()
    print(f"left out by {LEFT_OUT.name}: {len(listed)}")
    found.update(dict.fromkeys(listed))

    for name, folder, rows in test_sets:
        kept = [r for r in rows if r[0] not in found]
        n_rooms = sum(c in ROOM for _, c in kept)
        print(f"\n{name}: {len(kept)} photos ({n_rooms} kitchen/bathroom/bedroom/living/child's room)")
        for checkpoint in args.checkpoints:
            scene, room = score(checkpoint, folder, kept, found)
            print(f"  {checkpoint.name:22} scene right {scene['right']}, unsure {scene['unsure']}, "
                  f"wrong {scene['wrong']} | rooms right {room['right']}, wrong {room['wrong']}, "
                  f"other {room['other']}")


if __name__ == "__main__":
    main()
