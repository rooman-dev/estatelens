"""Shared, read-only sky library for previews and full-resolution exports."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from core.image_io import imread_any

FOLDER = Path(__file__).resolve().parents[1] / "assets" / "skies"
TYPES = {"01": "day", "02": "day", "03": "golden", "04": "sunset",
         "05": "blue-hour", "06": "overcast", "07": "day", "08": "golden"}
PRESETS = tuple(sorted(p for p in FOLDER.glob("*") if p.suffix.lower() in (".jpg", ".png")))
DEFAULT = next((p for p in PRESETS if p.stem == "02-Scattered-Cumulus"), None)


def name(path):
    stem = Path(path).stem
    number, _, rest = stem.partition("-")
    return (rest if number.isdigit() and rest else stem).replace("-", " ")


def kind(path):
    return TYPES.get(path.stem.partition("-")[0], "day") if path in PRESETS else None


@lru_cache(maxsize=len(PRESETS))
def load(path):
    """Only preset files enter this cache. Custom sky photos stay user-editable."""
    if path not in PRESETS:
        raise ValueError("Unknown sky preset")
    bgr = imread_any(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot read {path.name}")
    height, width = bgr.shape[:2]
    if width > 2048:
        bgr = cv2.resize(bgr, (2048, max(1, round(height * 2048 / width))), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb.setflags(write=False)
    return rgb


def fit(sky, alpha):
    """Cover the detected sky rectangle, placing the crop flush against the photo top."""
    h, w = alpha.shape
    mask = alpha > .5
    if not mask.any():
        raise ValueError("No visible sky in the refined mask")
    cols = np.flatnonzero(mask.any(axis=0))
    rows = np.flatnonzero(mask.any(axis=1))
    left, right, bottom = int(cols[0]), int(cols[-1])+1, int(rows[-1])+1
    width = right - left
    sh, sw = sky.shape[:2]
    scale = max(width / sw, bottom / sh)
    cw, ch = max(1, round(width / scale)), max(1, round(bottom / scale))
    x = (sw - cw) // 2
    # Keep the brightest horizontal band near the horizon, using only available overscan.
    band = cv2.cvtColor(sky[:, x:x+cw], cv2.COLOR_RGB2GRAY).mean(axis=1)
    bright = int(np.argmax(cv2.GaussianBlur(band[:, None], (1, 0), max(1, sh / 40))))
    y = min(sh - ch, max(0, bright - round(ch * .9)))
    crop = sky[y:y+ch, x:x+cw]
    fitted = cv2.resize(crop, (width, bottom),
                        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(fitted, 0, h-bottom, left, w-right, cv2.BORDER_REPLICATE)
