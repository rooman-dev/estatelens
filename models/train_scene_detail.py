"""Teach SceneSense's third small layer: the more specific scene type, which is only shown on screen.

    python -m models.train_scene_detail data/datasets/places365 [--other FOLDER ...] [--save] [--out FILE]

The frozen ResNet18 inside scenesense_v4.pt turns each photo into 512 numbers; one new layer on those numbers is all
that is trained. scenesense_v4.pt itself is only read. The photos are the Places365 validation photos already in the
folder (filelist_places365-standard.tar and val_256.tar, 100 per category; research / non-commercial use), at most
MAX_PER_TYPE for each type. Nothing is downloaded.

Scoring is 5-fold cross-validation: every photo is judged by a layer that was taught without it and without its
near-copies. `--other` scores the finished layer on prepared folders it never learns from (ADE20K, Indoor-67), without
near-copies of the photos it did learn from. Photos listed in eval/scenesense_left_out.txt are never scored.
The answer is the one the app would show: it has to fit SceneSense's own main type and be at least
DETAIL_MIN_PROB sure. "something else" is taught too, so that a pantry or a street does not have to become one of the types.
"""

import argparse
import tarfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from models.prepare_places import ade_name, read_member
from models.scenesense_net import (DETAIL_CHECKPOINT, DETAIL_FITS, DETAIL_MIN_PROB, ELSE, V4_CHECKPOINT, _load, _softmax,
                                   to_input)
from models.train_scenesense import fit_softmax, load_rows, softmax, versions
from processing.scenesense import room_decision

CATEGORIES = {
    "bedroom": "bedroom bedchamber childs_room dorm_room hotel_room nursery",
    "living room": "living_room television_room",
    "dining room": "dining_room",
    "kitchen": "kitchen",
    "bathroom": "bathroom shower",
    "office": "office home_office office_cubicles",
    "corridor": "corridor",
    "stairs": "staircase",
    "classroom": "classroom kindergarden_classroom lecture_room",
    "house front": "house mansion cottage chalet beach_house manufactured_home",
    "garden": "botanical_garden formal_garden vegetable_garden japanese_garden zen_garden topiary_garden yard lawn",
    "balcony": "balcony_exterior balcony_interior",
    "pool": "swimming_pool_outdoor",
    ELSE: """attic basement closet pantry storage_room utility_room garage_indoor lobby conference_room waiting_room playroom
          recreation_room home_theater wet_bar dressing_room dining_hall alley street plaza park castle skyscraper
          office_building apartment_building_outdoor hotel_outdoor driveway garage_outdoor gazebo_exterior village""",
}
MAX_PER_TYPE = 1500
LEFT_OUT = Path(__file__).resolve().parents[1] / "eval" / "scenesense_left_out.txt"
SAME_PHOTO = 0.95           # cosine similarity of the 512 numbers from which two photos count as copies
FOLDS = 5
L2 = 3e-2


def places_photos(folder, wanted):
    """Yield (photo name, category, BGR image) for the wanted categories of the validation set."""
    with tarfile.open(folder / "filelist_places365-standard.tar") as tar:
        names = {int(line.split()[1]): ade_name(line.split()[0])
                 for line in read_member(tar, "categories_places365.txt").splitlines() if line.strip()}
        category = {name: names[int(label)] for name, label in
                    (line.split() for line in read_member(tar, "places365_val.txt").splitlines())}
    missing = wanted - set(names.values())
    if missing:
        raise SystemExit(f"not Places365 categories: {sorted(missing)}")
    with tarfile.open(folder / "val_256.tar") as tar:
        for member in tar:
            name = Path(member.name).name
            if member.isfile() and category.get(name) in wanted:
                image = cv2.imdecode(np.frombuffer(tar.extractfile(member).read(), np.uint8), cv2.IMREAD_COLOR)
                if image is not None:
                    yield Path(name).stem, category[name], image


def features(folder):
    """(names, categories, photos x versions x 512), from the frozen part of scenesense_v4.pt. Cached in the folder."""
    import torch
    cache = folder / "scene_detail_features.npz"
    wanted = {c for names in CATEGORIES.values() for c in names.split()}
    if cache.exists():
        saved = np.load(cache)
        if set(saved["categories"]) == wanted:
            return saved["names"], saved["categories"], saved["x"]
    backbone, _head = _load(V4_CHECKPOINT)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = backbone.to(device)
    names, categories, x, waiting = [], [], [], []

    def flush():
        with torch.no_grad():
            x.append(backbone(torch.from_numpy(np.stack(waiting)).to(device)).mean(dim=(2, 3)).cpu().numpy())
        waiting.clear()

    for name, category, image in places_photos(folder, wanted):
        names.append(name)
        categories.append(category)
        waiting.extend(to_input(v) for v in versions(image))
        if len(waiting) >= 256:
            flush()
    if waiting:
        flush()
    x = np.concatenate(x).reshape(len(names), -1, 512)
    np.savez(cache, names=names, categories=categories, x=x)
    return np.array(names), np.array(categories), x


def copies(x):
    """A group number per photo: near-copies share one, so they are always in the same fold."""
    unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    group = np.arange(len(x))
    for start in range(0, len(x), 1000):
        for i, j in np.argwhere(unit[start:start + 1000] @ unit.T >= SAME_PHOTO):
            if i + start < j:
                group[group == group[j]] = group[i + start]
    return group


def other_photos(folders, skip):
    """(names, categories, photos x 512) of the prepared photos whose category is one of ours."""
    import torch
    backbone, _head = _load(V4_CHECKPOINT)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = backbone.to(device)
    known = {c for names in CATEGORIES.values() for c in names.split()}
    rows = [(folder, name, category) for folder in folders for split in ("train", "val", "test")
            for name, category in load_rows(folder, split) if category in known and name not in skip]
    x = []
    for start in range(0, len(rows), 64):
        batch = np.stack([to_input(cv2.imread(str(f / f"{n}.jpg"))) for f, n, _c in rows[start:start + 64]])
        with torch.no_grad():
            x.append(backbone(torch.from_numpy(batch).to(device)).mean(dim=(2, 3)).cpu().numpy())
    return [n for _f, n, _c in rows], [c for _f, _n, c in rows], np.concatenate(x)


def shown(main, probabilities, types):
    """What the app would show for this photo: a type, or None."""
    best = int(np.argmax(probabilities))
    fits = types[best] in DETAIL_FITS.get(main, ())
    return types[best] if fits and probabilities[best] >= DETAIL_MIN_PROB else None


def main_types(x):
    """SceneSense v4's own main type for each photo."""
    _backbone, head = _load(V4_CHECKPOINT)
    z = (x - head["mean"]) / head["std"]
    out = []
    for row in z:
        rooms = _softmax(row @ head["room_w"] + head["room_b"])
        out.append(room_decision(float(_softmax(row @ head["scene_w"] + head["scene_b"])[1]),
                                 dict(zip(("kitchen", "bathroom", "bedroom-living", "other"), map(float, rooms))))[0])
    return out


def report(truth, answers, title):
    """Print right / wrong / no answer per type, and the mix-ups. -> {type: (share right of its photos that got an
    answer, share right of the photos that were called it)}"""
    print(f"\n{title}\n{'type':14}{'photos':>7}{'right':>7}{'wrong':>7}{'none':>7}{'right if answered':>19}{'right if named':>16}")
    scores = {}
    for kind in [k for k in CATEGORIES if k in set(truth)]:
        got = [a for t, a in zip(truth, answers) if t == kind]
        named = [t for t, a in zip(truth, answers) if a == kind]
        right, none = got.count(kind), got.count(None)
        wrong = len(got) - right - none
        if kind == ELSE:
            print(f"{kind:14}{len(got):7}{'':7}{wrong:7}{none:7}")
            continue
        scores[kind] = right / max(right + wrong, 1), named.count(kind) / max(len(named), 1)
        print(f"{kind:14}{len(got):7}{right:7}{wrong:7}{none:7}{scores[kind][0]:19.1%}{scores[kind][1]:16.1%}")
    mixed = Counter((t, a) for t, a in zip(truth, answers) if a not in (None, t))
    print("mix-ups: " + ", ".join(f"{t} called {a} {n}" for (t, a), n in mixed.most_common(20)))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--other", type=Path, nargs="*", default=[])
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--out", type=Path, default=DETAIL_CHECKPOINT)
    parser.add_argument("--leave-out", nargs="*", default=[], help="types that scored too low: taught, but never shown")
    args = parser.parse_args()
    import torch

    names, categories, x = features(args.folder)
    types = list(CATEGORIES)
    type_of = {c: types.index(kind) for kind, cs in CATEGORIES.items() for c in cs.split()}
    y = np.array([type_of[c] for c in categories])
    keep = np.concatenate([np.flatnonzero(y == k)[:MAX_PER_TYPE] for k in range(len(types))])
    names, x, y = names[keep], x[keep], y[keep]
    print(f"{len(y)} photos: " + ", ".join(f"{t} {n}" for t, n in zip(types, np.bincount(y))))

    mean, std = x.mean((0, 1)), x.std((0, 1)) + 1e-6
    z = (x - mean) / std
    group = copies(x[:, 0])
    numbers = np.unique(group)
    fold_of = dict(zip(numbers, np.random.default_rng(0).permutation(len(numbers)) % FOLDS))
    fold = np.array([fold_of[g] for g in group])
    print(f"{len(y) - len(numbers)} near-copies kept together")
    p = np.zeros((len(y), len(types)))
    for k in range(FOLDS):
        train = fold != k
        w, b = fit_softmax(z[train].reshape(-1, z.shape[2]), np.repeat(y[train], z.shape[1]), len(types), L2)
        p[~train] = softmax(z[~train, 0] @ w + b)
    listed = {line.split()[0] for line in LEFT_OUT.read_text(encoding="utf-8").splitlines()
              if line.strip() and not line.startswith("#")}
    scored = [i for i, name in enumerate(names) if name not in listed]
    mains = main_types(x[:, 0])
    truth = [types[y[i]] for i in scored]
    report(truth, [types[p[i].argmax()] if p[i].max() >= DETAIL_MIN_PROB and types[p[i].argmax()] != ELSE else None for i in scored],
           "Places365, the new layer alone (cross-validation)")
    answers = [shown(mains[i], p[i], types) for i in scored]
    report(truth, answers, "Places365, as the app shows it, with the main type (cross-validation)")

    w, b = fit_softmax(z.reshape(-1, z.shape[2]), np.repeat(y, z.shape[1]), len(types), L2)
    if args.other:
        other_names, other_categories, other = other_photos(args.other, listed)
        learned = x.reshape(-1, x.shape[2])
        learned = learned / np.linalg.norm(learned, axis=1, keepdims=True)
        unit = other / np.linalg.norm(other, axis=1, keepdims=True)
        new = np.concatenate([(unit[k:k + 500] @ learned.T).max(1) for k in range(0, len(unit), 500)]) < SAME_PHOTO
        print(f"\n{len(new)} other photos, {int((~new).sum())} left out as near-copies of photos it learned from")
        q = softmax((other - mean) / std @ w + b)
        other_mains = main_types(other)
        other_truth = [types[type_of[c]] for c, ok in zip(other_categories, new) if ok]
        other_answers = [shown(m, r, types) for m, r, ok in zip(other_mains, q, new) if ok]
        report(other_truth, other_answers, "Photos from other collections, as the app shows it")
        report(truth + other_truth, answers + other_answers, "Both together")

    if args.save:
        state = {k: torch.from_numpy(np.asarray(v, np.float32)) for k, v in dict(mean=mean, std=std, w=w, b=b).items()}
        torch.save({**state, "types": types, "hidden": list(args.leave_out), "backbone": V4_CHECKPOINT.name}, args.out)
        print(f"saved {args.out} ({args.out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
