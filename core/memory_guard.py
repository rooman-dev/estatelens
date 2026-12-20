"""Memory guard: never start a fusion that won't fit in free memory.

    choose_half_size(bracket, want_half) -> (half_size, note or None)

Before each bracket is fused, its memory need is estimated from the frame count
and pixel count. If full size was asked for but won't fit in the memory that is
actually free right now, that bracket is fused at half size instead and the note
says why. A bracket that doesn't fit at half size either is refused (NotEnoughMemory).
Running out of RAM on Windows means heavy swapping (the app freezes for
minutes) or a crash; a half-size result is the better outcome.

Half size loses nothing for the web copy: a 20 MP camera at half size is about
2,600 px on the long edge, above DataShield's 2,048 px.

The estimate is linear in pixels x frames (decoding and Mertens fusion both are).
Measured 28 Nov 2026 on 4 real brackets (3-5 frames, 3 cameras), whole-image
fusion + straightening + enhancement at half size: 58.5-66.8 MB of extra memory
per frame per output megapixel, i.e. about 60 bytes per pixel per frame.
"""

from pathlib import Path

import cv2
import psutil

from core.image_io import imread_any
from core.prototype import JPEG_EXTS, RAW_EXTS, TIFF_EXTS

MB_PER_FRAME_MEGAPIXEL = 62.0   # measured range 58.5-66.8 (see module docstring)
SAFETY_FACTOR = 1.3             # covers the measured spread and other apps changing their use
RESERVE_MB = 300                # left free for the app's own windows and the system


class NotEnoughMemory(Exception):
    """A bracket doesn't fit in memory even at half size. The message is written for the user."""


def _header_size(path):
    """(width, height) from a JPEG or TIFF header, or None. Pillow comes with torchvision."""
    try:
        from PIL import Image
        with Image.open(path) as image:
            return image.size
    except Exception:                   # Pillow doesn't know 16-bit colour TIFFs, for example
        return None


def frame_megapixels(path, half_size):
    """Decoded size of one frame in megapixels, without decoding a RAW (header only)."""
    path = Path(path)
    if path.suffix.lower() in RAW_EXTS:
        import rawpy
        with rawpy.imread(str(path)) as raw:
            pixels = raw.sizes.width * raw.sizes.height
    elif path.suffix.lower() in JPEG_EXTS | TIFF_EXTS:
        size = _header_size(path)
        if size is None:
            image = imread_any(path, cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f"could not read {path.name}")
            size = image.shape[:2]
        pixels = size[0] * size[1]
    else:
        raise ValueError(f"unsupported frame type: {path.name}")
    return pixels / (4 if half_size else 1) / 1e6


def estimate_mb(bracket, half_size):
    """Extra memory (MB) the fusion of `bracket` needs, before the safety factor."""
    # The largest frame decides: a phone may switch lens mid-bracket, and the sizes then differ.
    megapixels = max(frame_megapixels(f["path"], half_size) for f in bracket)
    return MB_PER_FRAME_MEGAPIXEL * megapixels * len(bracket)


def free_mb():
    return psutil.virtual_memory().available / 2**20


def choose_half_size(bracket, want_half, available_mb=None):
    """-> (half_size to use, note for the user or None).

    Full size requested: used only if the estimate (with safety factor) fits in free
    memory minus a reserve; otherwise half size, with a note giving the numbers.
    Half size, requested or not, must fit too: if it doesn't, NotEnoughMemory is raised.
    """
    need = estimate_mb(bracket, half_size=False) * SAFETY_FACTOR
    free = (free_mb() if available_mb is None else available_mb) - RESERVE_MB
    if not want_half and need <= free:
        return False, None
    if need / 4 > free:                 # half size has a quarter of the pixels
        raise NotEnoughMemory(f"Not enough free memory: this bracket needs about {need / 4 / 1024:.1f} GB "
                              f"even at half size, and {max(free, 0) / 1024:.1f} GB is free. "
                              "Close other programs and try again.")
    if want_half:
        return True, None
    return True, (f"full size needs ~{need / 1024:.1f} GB, {max(free, 0) / 1024:.1f} GB free: "
                  f"used half size")
