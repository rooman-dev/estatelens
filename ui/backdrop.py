"""The blurred, dark picture behind the Sky and Scene pages: the new sky in the photo, or the photo itself."""

from collections import OrderedDict
from functools import lru_cache

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap

from processing import sky_presets
from ui.sky_gallery import own_thumbnail, thumbnail
from ui.step_previews import to_array, to_qimage

SMALL = 96              # px: the picture is blurred at this size; making one backdrop takes about 14 ms, once
# (blur in px of the small picture, colour strength, share of the light that stays)
SKY, PHOTO = (SMALL / 14, 1.45, 0.36), (2.4, 2.4, 0.4)
CEILING = 0.058         # relative luminance no part may pass, so grey text on it keeps 4.5 : 1
KEEP = 24               # finished backdrops, a small picture each


@lru_cache(maxsize=16)
def sky_picture(path):
    """A small picture of a sky, or None if its file can't be read any more: then the ground stays plain."""
    try:
        return thumbnail(path) if path in sky_presets.PRESETS else own_thumbnail(path)
    except (ValueError, OSError):
        return None


def darkened(rgb, look=SKY):
    """A small RGB picture -> the same colours, blurred and dark, as floats 0 to 255."""
    blur, colour, share = look
    height, width = rgb.shape[:2]
    scale = SMALL / max(height, width)
    small = cv2.resize(rgb, (max(2, round(width * scale)), max(2, round(height * scale))), interpolation=cv2.INTER_AREA)
    soft = cv2.GaussianBlur(small.astype(np.float32), (0, 0), blur, borderType=cv2.BORDER_REPLICATE)
    grey = soft.mean(axis=2, keepdims=True)
    soft = np.clip(grey + (soft - grey) * colour, 0, 255) * share
    light = (soft / 255) ** 2.2 @ np.float32([0.2126, 0.7152, 0.0722])
    if look is SKY:                         # one factor for the whole sky, so its shape stays
        light = np.full_like(light, light.max())
    # In a photo only the parts that are too light, such as a lamp, get darker: the rest stays clearly visible.
    return soft * (np.minimum(1.0, CEILING / np.maximum(light, 1e-6)) ** (1 / 2.2))[..., None]


class Backdrops:
    """Makes each backdrop once. `picture` is asked for only when it is not there yet."""

    def __init__(self):
        self._made = OrderedDict()      # (key, width, height) -> QPixmap

    def get(self, key, size, picture, look=SKY):
        """`key` names the picture and changes with it; `size` is the QSize it has to fill, in real pixels."""
        full = key, size.width(), size.height()
        if full not in self._made:
            image = picture()
            if image is None or image.isNull() or size.isEmpty():
                return None
            self._made[full] = self._make(image, size, look)
            while len(self._made) > KEEP:
                self._made.popitem(last=False)
        self._made.move_to_end(full)
        return self._made[full]

    @staticmethod
    def _make(image, size, look=SKY):
        soft = darkened(to_array(image.scaled(2 * SMALL, 2 * SMALL, Qt.KeepAspectRatio, Qt.FastTransformation)), look)
        # Cut to the window's shape, enlarge in fine steps, and add a grain of half a level: no bands.
        height, width = soft.shape[:2]
        share = size.width() / size.height()
        if width / height > share:
            cut = max(2, round(height * share))
            soft = soft[:, (width - cut) // 2:][:, :cut]
        else:
            cut = max(2, round(width / share))
            soft = soft[(height - cut) // 2:][:cut]
        half = max(1, size.width() // 2), max(1, size.height() // 2)
        large = cv2.resize(np.ascontiguousarray(soft), half, interpolation=cv2.INTER_CUBIC)
        grain = np.random.default_rng(0).random(large.shape[:2], np.float32)[..., None]
        return QPixmap.fromImage(to_qimage(np.clip(large + grain, 0, 255).astype(np.uint8)))
