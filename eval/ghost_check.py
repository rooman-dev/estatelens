"""Reproducible check for LumaMerge's de-ghosting (processing/lumamerge.py), with numbers for the report.

A synthetic room (with a bright window) is "photographed" at three exposures through a
camera curve, with clipping and noise. A person-sized object stands somewhere different
in each exposure. The ideal result is the merge of the same bracket with the object where
the middle (reference) exposure saw it, in every frame. Measured against that ideal:

  ghost area   mean error where the object stood in the other two frames (ghosts appear here)
  static area  mean error far from any object position (de-ghosting must not touch it)

Also checked: a bracket with nothing moving, and one whose frames are 1 px out of line
(what alignment leaves behind), must not be changed at all.

    python -m eval.ghost_check [--save data/ghost_check]
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from processing.lumamerge import remove_ghosts

H, W = 600, 900
EXPOSURES = (0.25, 1.0, 4.0)
OBJECT_X = (150, 400, 650)       # where the object stands in each frame; the middle one is the reference
OBJECT_W, OBJECT_H, OBJECT_Y = 110, 330, 220


def radiance(seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    room = 0.08 + 0.10 * xx / W + 0.05 * yy / H
    texture = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 2) * 0.02
    scene = np.dstack([room * 1.00, room * 0.95, room * 0.85]) + texture[:, :, None]
    scene[60:260, 520:820] = (2.4, 2.6, 3.0)                    # bright window: clips in the long exposure
    scene[300:560, 40:300] = (0.30, 0.18, 0.10)                 # sofa
    scene[330:420, 600:880] = (0.05, 0.05, 0.06)                # dark cabinet: noisy in the short exposure
    return np.clip(scene, 0.001, None).astype(np.float32)


def with_object(scene, x, seed=1):
    out = scene.copy()
    rng = np.random.default_rng(seed)
    body = np.full((OBJECT_H, OBJECT_W, 3), (0.22, 0.12, 0.30), np.float32)
    body += cv2.GaussianBlur(rng.normal(0, 1, (OBJECT_H, OBJECT_W)).astype(np.float32), (0, 0), 1.5)[:, :, None] * 0.03
    out[OBJECT_Y:OBJECT_Y + OBJECT_H, x:x + OBJECT_W] = body
    return out


def photograph(scene, exposure, seed, shift=0):
    rng = np.random.default_rng(seed)
    value = 255 * np.clip(scene * exposure, 0, 1) ** (1 / 2.2)
    value = value + rng.normal(0, 1.2, value.shape)            # sensor noise, in 0-255 levels
    if shift:
        value = np.roll(value, shift, axis=1)
    return np.clip(value, 0, 255).astype(np.float32)


def merge(frames):
    return np.clip(cv2.createMergeMertens().process(frames) * 255, 0, 255)


def object_box(x, pad=0):
    mask = np.zeros((H, W), bool)
    mask[max(0, OBJECT_Y - pad):OBJECT_Y + OBJECT_H + pad, max(0, x - pad):x + OBJECT_W + pad] = True
    return mask


def run(save=None):
    scene = radiance()
    moving = [photograph(with_object(scene, x), e, seed=10 + k) for k, (x, e) in enumerate(zip(OBJECT_X, EXPOSURES))]
    ideal_frames = [photograph(with_object(scene, OBJECT_X[1]), e, seed=10 + k) for k, e in enumerate(EXPOSURES)]
    ideal = merge(ideal_frames)
    before = merge(moving)
    result = remove_ghosts(moving)
    after = merge(result.images)

    ghost = object_box(OBJECT_X[0]) | object_box(OBJECT_X[2])
    static = ~(object_box(OBJECT_X[0], 40) | object_box(OBJECT_X[1], 40) | object_box(OBJECT_X[2], 40))
    report = {
        "ghost_before": float(np.abs(before - ideal)[ghost].mean()),
        "ghost_after": float(np.abs(after - ideal)[ghost].mean()),
        "static_before": float(np.abs(before - ideal)[static].mean()),
        "static_after": float(np.abs(after - ideal)[static].mean()),
        "replaced": [round(f, 4) for f in result.fractions],
    }

    still = [photograph(scene, e, seed=20 + k) for k, e in enumerate(EXPOSURES)]
    still_result = remove_ghosts(still)
    report["still_changed_px"] = int(sum((a != b).any(axis=2).sum() for a, b in zip(still, still_result.images)))
    shifted = [photograph(scene, e, seed=30 + k, shift=(1 if k != 1 else 0)) for k, e in enumerate(EXPOSURES)]
    shifted_result = remove_ghosts(shifted)
    report["shifted_1px_changed_px"] = int(sum((a != b).any(axis=2).sum()
                                               for a, b in zip(shifted, shifted_result.images)))

    if save:
        save = Path(save)
        save.mkdir(parents=True, exist_ok=True)
        strip = np.hstack([ideal, before, after]).astype(np.uint8)
        cv2.imwrite(str(save / "ideal_before_after.jpg"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--save", type=Path, help="write ideal | before | after as one picture")
    r = run(parser.parse_args().save)
    print(f"ghost area : error {r['ghost_before']:.1f} before -> {r['ghost_after']:.1f} after (levels of 255)")
    print(f"static area: error {r['static_before']:.2f} before -> {r['static_after']:.2f} after")
    print(f"replaced per frame: {r['replaced']}")
    print(f"nothing moving: {r['still_changed_px']} px changed; frames 1 px apart: {r['shifted_1px_changed_px']} px changed")


if __name__ == "__main__":
    main()
