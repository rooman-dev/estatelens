"""Shared, read-only sky library for previews and full-resolution exports."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from core.image_io import imread_any

FOLDER = Path(__file__).resolve().parents[1] / "assets" / "skies"
# Your own photos can be added to the folder. Their type comes from the file name: "my-blue-hour.jpg".
WORDS = (("blue-hour", "blue-hour"), ("night", "blue-hour"), ("dusk", "blue-hour"), ("sunset", "sunset"),
         ("golden", "golden"), ("sunrise", "golden"), ("dawn", "golden"), ("overcast", "overcast"),
         ("cloudy", "overcast"), ("grey", "overcast"), ("gray", "overcast"))
STRONG_LIGHT = ("clear", "sunny", "scattered")               # day skies with hard sunlight
TYPES = {"01": "day", "02": "day", "03": "golden", "04": "sunset",
         "05": "blue-hour", "06": "overcast", "07": "day", "08": "golden",
         "09": "blue-hour", "10": "blue-hour", "11": "blue-hour"}
PRESETS = tuple(sorted(p for p in FOLDER.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")))
DEFAULT = next((p for p in PRESETS if p.stem == "07-Morning-Cirrus"), None)

BY_HAND = ("09", "10", "11")       # evening and night skies: only for Preview sky and Save version
NIGHT_LOOK = ("10", "11")          # chosen with Night look on

STRAY = 0.002                      # share of the sky's pixels that may lie outside the fitted sky


def name(path):
    stem = Path(path).stem
    number, _, rest = stem.partition("-")
    return (rest if number.isdigit() and rest else stem).replace("-", " ")


def type_of(path):
    """day, golden, sunset, blue-hour or overcast, for any sky photo. None: the generated blue sky."""
    if path is None:
        return "day"
    words = "-".join(Path(path).stem.lower().replace("_", " ").replace("-", " ").split())
    for word, found in WORDS:
        if word in words:
            return found
    return TYPES.get(words.partition("-")[0], "day") if Path(path) in PRESETS else "day"


def kind(path):
    return type_of(path) if path in PRESETS else None


def _is_one_of(path, numbers):
    return path in PRESETS and Path(path).stem.partition("-")[0] in numbers


def by_hand_only(path):
    """True for the skies that Process and Run on this photo never use."""
    return _is_one_of(path, BY_HAND)


def night_look(path):
    """Whether Night look starts switched on for this sky."""
    return _is_one_of(path, NIGHT_LOOK)


def strong_light(path):
    """True for skies that go with hard sun or a sunset."""
    if path is None or type_of(path) in ("golden", "sunset"):
        return True
    return type_of(path) == "day" and any(word in Path(path).stem.lower() for word in STRONG_LIGHT)


@lru_cache(maxsize=max(8, len(PRESETS)))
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
    # Ignore the last few pixels in each direction: one stray pixel must not move the whole sky.
    cols, rows = mask.sum(axis=0), mask.sum(axis=1)
    stray = STRAY * int(mask.sum())
    left = int(np.searchsorted(np.cumsum(cols), stray, side="right"))
    right = w - int(np.searchsorted(np.cumsum(cols[::-1]), stray, side="right"))
    bottom = h - int(np.searchsorted(np.cumsum(rows[::-1]), stray, side="right"))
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
