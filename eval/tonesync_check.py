"""Does ToneSync make a shoot look more consistent? Measured with yardsticks ToneSync doesn't use.

    python -m eval.tonesync_check "data/shoots/house 1/raw" data/tone_check/house1 [--half-size]

ToneSync measures median L of unclipped pixels and the a/b of the near-neutral pixel cluster,
then moves each photo toward the group median. Re-measuring those would only show it hit its
own target. This instead measures, per group, before and after:

  brightness  mean L over ALL pixels, and the 25th / 75th percentile of L
  colour cast grey-world estimate: mean a/b over all pixels
  look        CIEDE2000 colour difference between every pair of photos' mean colours
  harm        clipped pixels, contrast (std of L), and how far each photo moved (mean dE00)

The photos are made the way the desktop app makes them (fuse, straighten, enhance; cached in
the output folder) and grouped the way the app groups them (SceneSense; unsure left alone).
"""

import argparse
import itertools
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import prototype as P                      # noqa: E402
from processing import tonesync as T                 # noqa: E402


def ciede2000(lab1, lab2):
    """CIEDE2000 between Lab arrays (..., 3), L 0-100. Sharma, Wu & Dalal (2005)."""
    L1, a1, b1 = np.moveaxis(np.asarray(lab1, np.float64), -1, 0)
    L2, a2, b2 = np.moveaxis(np.asarray(lab2, np.float64), -1, 0)
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cm = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cm ** 7 / (Cm ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dh = h2p - h1p
    dh = np.where(C1p * C2p == 0, 0, np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh)))
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lpm, Cpm = (L1 + L2) / 2, (C1p + C2p) / 2
    hsum = h1p + h2p
    hpm = np.where(C1p * C2p == 0, hsum,
                   np.where(np.abs(h1p - h2p) <= 180, hsum / 2, np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2)))
    Tt = (1 - 0.17 * np.cos(np.radians(hpm - 30)) + 0.24 * np.cos(np.radians(2 * hpm))
          + 0.32 * np.cos(np.radians(3 * hpm + 6)) - 0.20 * np.cos(np.radians(4 * hpm - 63)))
    dtheta = 30 * np.exp(-(((hpm - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cpm ** 7 / (Cpm ** 7 + 25.0 ** 7))
    Sl = 1 + 0.015 * (Lpm - 50) ** 2 / np.sqrt(20 + (Lpm - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cpm, 1 + 0.015 * Cpm * Tt
    Rt = -np.sin(np.radians(2 * dtheta)) * Rc
    return np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh))


def lab(bgr):
    """uint8 BGR -> float Lab with L 0-100, a/b signed."""
    out = cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    return out


def describe(bgr):
    L = lab(bgr)
    return {"mean_L": float(L[..., 0].mean()), "p25": float(np.percentile(L[..., 0], 25)),
            "p75": float(np.percentile(L[..., 0], 75)), "a": float(L[..., 1].mean()), "b": float(L[..., 2].mean()),
            "mean_lab": L.reshape(-1, 3).mean(axis=0), "std_L": float(L[..., 0].std()),
            "clipped": float(((bgr == 0) | (bgr == 255)).all(axis=2).mean())}


def spread(stats):
    """How different a group of photos is, by each yardstick (smaller = more consistent)."""
    pairs = list(itertools.combinations(stats, 2))
    return {"mean L (std)": float(np.std([s["mean_L"] for s in stats])),
            "25th pct L (std)": float(np.std([s["p25"] for s in stats])),
            "75th pct L (std)": float(np.std([s["p75"] for s in stats])),
            "grey-world cast (mean distance to group)": float(np.mean(
                [np.hypot(s["a"] - np.mean([t["a"] for t in stats]), s["b"] - np.mean([t["b"] for t in stats]))
                 for s in stats])),
            "dE00 between photos (mean of pairs)": float(np.mean([ciede2000(p["mean_lab"], q["mean_lab"])
                                                                  for p, q in pairs]))}


def make_outputs(raw, out, half_size):
    out.mkdir(parents=True, exist_ok=True)
    brackets, _ = P.group_brackets(P.find_frames(raw))
    images = {}
    for n, bracket in enumerate(brackets, 1):
        path = out / f"{n:02d}.png"
        if not path.exists():
            rgb, _note = P.fuse_to_image(bracket, half_size, True)
            cv2.imwrite(str(path), cv2.cvtColor(P.enhance(rgb), cv2.COLOR_RGB2BGR))
        images[path.stem] = cv2.imread(str(path))
    return images


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--half-size", action="store_true")
    args = ap.parse_args()
    check = ciede2000([50, 2.6772, -79.7751], [50, 0, -82.7485])     # Sharma et al. 2005, pair 1: 2.0425
    assert abs(check - 2.0425) < 1e-3, check

    from processing.scenesense import is_exterior
    images = make_outputs(args.raw, args.out, args.half_size)
    groups = {n: T.scene_group(*is_exterior(im, db_path=None)) for n, im in images.items()}
    matched = {n: im for n, im in images.items() if groups[n] != T.UNSURE_GROUP}
    result = T.sync_gallery(matched, {n: groups[n] for n in matched}, db_path=None)
    after = {n: result.corrected.get(n, im) for n, im in images.items()}
    for r in result.reports:
        print(f"  {r.name} {r.group:9s} {r.status:9s} {r.reason or ''}")
    for n in images:
        if groups[n] == T.UNSURE_GROUP:
            print(f"  {n} unsure    skipped   (SceneSense unsure: left alone, as in the app)")

    for group in sorted(set(groups.values()) - {T.UNSURE_GROUP}):
        names = [n for n in images if groups[n] == group]
        if len(names) < 2:
            continue
        b = [describe(images[n]) for n in names]
        a = [describe(after[n]) for n in names]
        sb, sa = spread(b), spread(a)
        print(f"\n{group}: {len(names)} photos, {sum(n in result.corrected for n in names)} corrected")
        for k in sb:
            print(f"  {k:42s} {sb[k]:6.2f} -> {sa[k]:6.2f}   ({100 * (sa[k] - sb[k]) / sb[k]:+.0f}%)")
        moved = [float(ciede2000(lab(images[n]), lab(after[n])).mean()) for n in names]
        print(f"  {'how far each photo moved (mean dE00)':42s} max {max(moved):.2f}, mean {np.mean(moved):.2f}")
        print(f"  {'contrast, std of L (mean)':42s} {np.mean([s['std_L'] for s in b]):6.2f} -> "
              f"{np.mean([s['std_L'] for s in a]):6.2f}")
        print(f"  {'clipped pixels (mean %)':42s} {100 * np.mean([s['clipped'] for s in b]):6.3f} -> "
              f"{100 * np.mean([s['clipped'] for s in a]):6.3f}")
        sheet = np.vstack([np.hstack([cv2.resize(x[n], (240, int(240 * x[n].shape[0] / x[n].shape[1])))[:320]
                                      for n in names]) for x in (images, after)])
        cv2.imwrite(str(args.out / f"before_after_{group}.jpg"), sheet)


if __name__ == "__main__":
    main()
