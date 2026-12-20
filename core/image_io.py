"""Read and write images at any path.

    imread_any(path, flags)          -> image, or None if it can't be read
    imwrite_any(path, image, params) -> True, or False if it can't be written

OpenCV's own imread and imwrite fail on Windows when a folder or file name has
characters outside the system's code page (Urdu, for example). Here Python opens the
file and OpenCV only decodes or encodes the bytes. Flags, parameters and return values
are the same as for cv2.imread and cv2.imwrite.
"""

from pathlib import Path

import cv2
import numpy as np


def imread_any(path, flags=cv2.IMREAD_COLOR):
    try:
        return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)
    except (OSError, cv2.error):        # missing or locked file; empty file
        return None


def imwrite_any(path, image, params=()):
    ok, data = cv2.imencode(Path(path).suffix, image, list(params))
    if not ok:
        return False
    try:
        data.tofile(str(path))
    except OSError:                     # read-only folder, full disk
        return False
    return True
