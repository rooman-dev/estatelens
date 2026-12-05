"""Teach SceneSense's two small layers from labelled photos, with 5-fold cross-validation.

    python -m models.train_scenesense data/ade_subset [--save]

The folder holds <image id>.jpg files and lists "image_id category split" per line
(subset.txt, extra.txt). Only lines marked 'train' are used. Every photo also appears
darker, brighter and as a tall crop, because merged phone photos look like that; all
versions of a photo stay in the same fold, so none is tested on a copy of itself.

Labels come from ADE20K scene names (research / non-commercial use).
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from models.scenesense_net import CHECKPOINT, ROOMS, build_backbone, embed, to_input

INTERIOR = set("""kitchen bathroom bedroom living_room dining_room corridor childs_room office home_office
classroom conference_room attic staircase playroom nursery lobby waiting_room basement closet utility_room""".split())
ROOM_OF = {"kitchen": 0, "bathroom": 1, "bedroom": 2, "living_room": 2, "childs_room": 2, "nursery": 2}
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


def load_rows(folder):
    rows = {}
    for name in ("subset.txt", "extra.txt"):
        if (folder / name).exists():
            for line in (folder / name).read_text().splitlines():
                image_id, category, split = line.split()
                if split == "train" and (folder / f"{image_id}.jpg").exists():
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
    """x: (N, 576); scene 0/1; room 0..3, or -1 for exteriors (not used for the room layer)."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = (x - mean) / std
    inside = room >= 0
    scene_w, scene_b = fit_softmax(z, scene, 2, L2_SCENE)
    room_w, room_b = fit_softmax(z[inside], room[inside], len(ROOMS), L2_ROOM)
    return dict(mean=mean, std=std, scene_w=scene_w, scene_b=scene_b, room_w=room_w, room_b=room_b)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--save", action="store_true", help=f"write {CHECKPOINT.name}")
    args = parser.parse_args()

    backbone = build_backbone(pretrained=True)
    ids, cats, x = [], [], []
    for image_id, category in load_rows(args.folder):
        bgr = cv2.imread(str(args.folder / f"{image_id}.jpg"))
        if bgr is None:
            continue
        x.append(embed(backbone, np.stack([to_input(v) for v in versions(bgr)])))
        ids.append(image_id)
        cats.append(category)
    x = np.stack(x)                                   # photos x versions x 576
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
    np.savez(args.folder / "scenesense_cv.npz", ids=np.array(ids), exterior=p_scene, room=p_room, label=room)

    if args.save:
        import torch
        head = fit(x.reshape(-1, x.shape[2]), np.repeat(scene, count), np.repeat(room, count))
        state = {k: torch.from_numpy(np.asarray(v, np.float32)) for k, v in head.items()}
        state["rooms"] = list(ROOMS)
        state["backbone"] = {k: v.half() if v.is_floating_point() else v for k, v in backbone.state_dict().items()}
        torch.save(state, CHECKPOINT)
        print(f"saved {CHECKPOINT} ({CHECKPOINT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
