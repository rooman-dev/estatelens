"""Teach SceneSense's two small layers from labelled photos, with 5-fold cross-validation.

    python -m models.train_scenesense data/ade_subset [more folders] [--save] [--out FILE]

Each folder holds <image id>.jpg files and lists "image_id category split" per line
(subset.txt, extra.txt, places.txt). Only lines marked 'train' are used. Every photo also
appears darker, brighter and as a tall crop, because merged phone photos look like that; all
versions of a photo stay in the same fold, so none is tested on a copy of itself.

Labels come from ADE20K scene names (research / non-commercial use). Places365 photos
(models/prepare_places.py) use the same names; a name not in INTERIOR counts as exterior,
so every indoor name a dataset uses must be listed there.

--places-net FILE uses the official ResNet18 taught on Places365 (resnet18_places365.pth.tar from
places2.csail.mit.edu, CC BY) as the frozen part, instead of the ImageNet MobileNetV3-Small.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from models.scenesense_net import CHECKPOINT, ROOMS, build_backbone, embed, to_input

INTERIOR = set("""kitchen bathroom bedroom living_room dining_room corridor childs_room office home_office
classroom conference_room attic staircase playroom nursery lobby waiting_room basement closet utility_room
bedchamber television_room dorm_room hotel_room shower pantry dressing_room storage_room recreation_room
home_theater wet_bar garage_indoor""".split())       # second line: Places365 names
ROOM_OF = {"kitchen": 0, "bathroom": 1, "bedroom": 2, "living_room": 2, "childs_room": 2, "nursery": 2,
           "shower": 1, "bedchamber": 2, "television_room": 2, "dorm_room": 2, "hotel_room": 2}
# Rooms a property shoot shows. With --base only these train the room layer: offices, classrooms,
# lobbies and the like are left out so "other" does not outnumber the named rooms.
HOME_ROOMS = set(ROOM_OF) | set("""dining_room corridor attic staircase playroom basement closet utility_room
home_office pantry dressing_room storage_room recreation_room home_theater garage_indoor""".split())
L2_SCENE, L2_ROOM = 1e-2, 3e-2
FOLDS = 5


def versions(bgr):
    """The photo itself, darker, brighter, and the middle as a tall phone-shaped crop."""
    def gamma(g):
        return cv2.LUT(bgr, (255 * (np.arange(256) / 255) ** g + 0.5).astype(np.uint8))
    h, w = bgr.shape[:2]
    tall = min(w, round(h * 9 / 16))
    left = (w - tall) // 2
    return [bgr, gamma(1.9), gamma(0.65), bgr[:, left:left + tall]]


def load_rows(folder, split="train"):
    """-> sorted [(image_id, category)] of one folder's photos in that split."""
    rows = {}
    for name in ("subset.txt", "extra.txt", "places.txt", "indoor.txt"):
        if (folder / name).exists():
            for line in (folder / name).read_text().splitlines():
                if not line.strip():
                    continue
                image_id, category, row_split = line.split()
                if row_split == split and (folder / f"{image_id}.jpg").exists():
                    rows[image_id] = category
    return sorted(rows.items())


def fit_softmax(x, y, classes, l2):
    import torch
    torch.manual_seed(0)
    x, y = torch.from_numpy(x).float(), torch.from_numpy(y).long()
    counts = torch.bincount(y, minlength=classes).float()
    weight = (counts.sum() / counts.clamp(min=1)).sqrt()      # rare classes count more, but not fully balanced
    w = torch.zeros(x.shape[1], classes, requires_grad=True)
    b = torch.zeros(classes, requires_grad=True)
    optimiser = torch.optim.LBFGS([w, b], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        optimiser.zero_grad()
        loss = torch.nn.functional.cross_entropy(x @ w + b, y, weight=weight) + l2 * (w ** 2).sum()
        loss.backward()
        return loss

    optimiser.step(closure)
    return w.detach().numpy(), b.detach().numpy()


def softmax(values):
    e = np.exp(values - values.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def fit(x, scene, room):
    """x: (N, features); scene 0/1; room 0..3, or -1 for exteriors (not used for the room layer)."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = (x - mean) / std
    inside = room >= 0
    scene_w, scene_b = fit_softmax(z, scene, 2, L2_SCENE)
    room_w, room_b = fit_softmax(z[inside], room[inside], len(ROOMS), L2_ROOM)
    return dict(mean=mean, std=std, scene_w=scene_w, scene_b=scene_b, room_w=room_w, room_b=room_b)


def places_backbone(path):
    """The official Places365 ResNet18 without its 365-way answer layer, in build_backbone's layout."""
    import torch
    saved = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    parts = {"conv1": "0", "bn1": "1", "layer1": "4", "layer2": "5", "layer3": "6", "layer4": "7"}
    state = {}
    for key, value in saved.items():
        part, rest = key.removeprefix("module.").split(".", 1)
        if part in parts:
            state[f"{parts[part]}.{rest}"] = value
    backbone = build_backbone(network="resnet18")
    backbone.load_state_dict(state)
    return backbone


def embed_folder(backbone, folder, rows, cache_name="scenesense_embeddings.npz"):
    """-> (ids, categories, photos x versions x features). The frozen network's answers are cached in
    <folder>/<cache_name>, one file per network, since they never change for the same photo."""
    cache_path = folder / cache_name
    cache = dict(np.load(cache_path)) if cache_path.exists() else {}
    ids, cats, x, added = [], [], [], False
    for image_id, category in rows:
        if image_id not in cache:
            bgr = cv2.imread(str(folder / f"{image_id}.jpg"))
            if bgr is None:
                continue
            cache[image_id] = embed(backbone, np.stack([to_input(v) for v in versions(bgr)]))
            added = True
        x.append(cache[image_id])
        ids.append(image_id)
        cats.append(category)
    if added:
        np.savez(cache_path, **cache)
    return ids, cats, x


def rooms_only(args, backbone, cache_name="scenesense_embeddings.npz"):
    """Keep --base's inside/outside layer and normalisation; train only the room layer, on HOME_ROOMS."""
    import torch
    base = torch.load(args.base, map_location="cpu", weights_only=True)
    mean, std = base["mean"].numpy(), base["std"].numpy()
    ids, cats, x = [], [], []
    for folder in args.folders:
        rows = [r for r in load_rows(folder) if r[1] in HOME_ROOMS]
        i, c, e = embed_folder(backbone, folder, rows, cache_name)
        ids += i
        cats += c
        x += e
    x = (np.stack(x) - mean) / std                    # photos x versions x features, in the base's scale
    room = np.array([ROOM_OF.get(c, 3) for c in cats])
    count = x.shape[1]
    print(f"{len(ids)} house-room photos, {count} versions each; rooms {np.bincount(room).tolist()}")

    fold = np.random.default_rng(0).permutation(len(ids)) % FOLDS
    p_room = np.zeros((len(ids), count, len(ROOMS)))
    for k in range(FOLDS):
        train = fold != k
        w, b = fit_softmax(x[train].reshape(-1, x.shape[2]), np.repeat(room[train], count), len(ROOMS), L2_ROOM)
        for v in range(count):
            p_room[~train, v] = softmax(x[~train, v] @ w + b)
    for v, name in enumerate(("as is", "darker", "brighter", "tall crop")):
        r = p_room[:, v]
        sure = r.max(1) >= 0.6
        print(f"{name:10} rooms: answered {sure.mean():.0%}, right when answered {(r.argmax(1) == room)[sure].mean():.1%}, "
              "recall " + ", ".join(f"{n} {(r[room == c].argmax(1) == c).mean():.0%}" for c, n in enumerate(ROOMS)))

    if args.save:
        w, b = fit_softmax(x.reshape(-1, x.shape[2]), np.repeat(room, count), len(ROOMS), L2_ROOM)
        state = dict(base)
        state["room_w"], state["room_b"] = torch.from_numpy(w.astype(np.float32)), torch.from_numpy(b.astype(np.float32))
        torch.save(state, args.out)
        print(f"saved {args.out}: inside/outside from {args.base.name}, new room layer")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--save", action="store_true", help="write the trained layers to --out")
    parser.add_argument("--out", type=Path, required=True,
                        help=f"where to save; pass a new name, not the app's {CHECKPOINT.name}")
    parser.add_argument("--base", type=Path,
                        help="keep this checkpoint's inside/outside layer; train only rooms, on HOME_ROOMS")
    parser.add_argument("--places-net", type=Path, help="resnet18_places365.pth.tar: use it as the frozen part")
    args = parser.parse_args()

    backbone = places_backbone(args.places_net) if args.places_net else build_backbone(pretrained=True)
    cache_name = "scenesense_embeddings_places.npz" if args.places_net else "scenesense_embeddings.npz"
    if args.base:
        return rooms_only(args, backbone, cache_name)
    ids, cats, x = [], [], []
    for folder in args.folders:
        i, c, e = embed_folder(backbone, folder, load_rows(folder), cache_name)
        ids += i
        cats += c
        x += e
    x = np.stack(x)                                   # photos x versions x features
    scene = np.array([c not in INTERIOR for c in cats], int)
    room = np.array([ROOM_OF.get(c, 3) if c in INTERIOR else -1 for c in cats])
    count = x.shape[1]
    print(f"{len(ids)} photos, {count} versions each; rooms {np.bincount(room[room >= 0]).tolist()}")

    fold = np.random.default_rng(0).permutation(len(ids)) % FOLDS
    p_scene, p_room = np.zeros((len(ids), count)), np.zeros((len(ids), count, len(ROOMS)))
    for k in range(FOLDS):
        train = fold != k
        head = fit(x[train].reshape(-1, x.shape[2]), np.repeat(scene[train], count), np.repeat(room[train], count))
        for v in range(count):
            z = (x[~train, v] - head["mean"]) / head["std"]
            p_scene[~train, v] = softmax(z @ head["scene_w"] + head["scene_b"])[:, 1]
            p_room[~train, v] = softmax(z @ head["room_w"] + head["room_b"])
    inside = room >= 0
    for v, name in enumerate(("as is", "darker", "brighter", "tall crop")):
        p, r = p_scene[:, v], p_room[inside, v]
        sure = r.max(1) >= 0.6
        print(f"{name:10} scene: right {((p > .5) == scene).mean():.3f}, unsure {((p > .2) & (p < .8)).mean():.1%}, "
              f"in->ext {(p[scene == 0] >= .8).mean():.1%}, ext->in {(p[scene == 1] <= .2).mean():.1%} | rooms: "
              f"answered {sure.mean():.0%}, right when answered {(r.argmax(1) == room[inside])[sure].mean():.1%}, recall "
              + ", ".join(f"{n} {(r[room[inside] == c].argmax(1) == c).mean():.0%}" for c, n in enumerate(ROOMS)))
    np.savez(args.folders[0] / f"{args.out.stem}_cv.npz", ids=np.array(ids), exterior=p_scene, room=p_room, label=room)

    if args.save:
        import torch
        head = fit(x.reshape(-1, x.shape[2]), np.repeat(scene, count), np.repeat(room, count))
        state = {k: torch.from_numpy(np.asarray(v, np.float32)) for k, v in head.items()}
        state["rooms"] = list(ROOMS)
        state["network"] = "resnet18" if args.places_net else "mobilenet_v3_small"
        state["backbone"] = {k: v.half() if v.is_floating_point() else v for k, v in backbone.state_dict().items()}
        torch.save(state, args.out)
        print(f"saved {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
