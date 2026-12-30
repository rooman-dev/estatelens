"""Plan fusion at the requested resolution before decoding the bracket.

Whole-image measurements on three cameras ranged from 58.5 to 66.8 MB per
frame per megapixel. Tiling reduces Mertens scratch space, but decoding,
registration, de-ghosting and the blend buffers still span the whole image.
"""

from math import isqrt
from pathlib import Path

import cv2
import psutil

from core.image_io import file_type, imread_any
from core.prototype import JPEG_EXTS, RAW_EXTS, TIFF_EXTS

MB_PER_FRAME_MEGAPIXEL = 62.0   # measured range 58.5-66.8 (see module docstring)
SAFETY_FACTOR = 1.3             # covers the measured spread and other apps changing their use
RESERVE_MB = 300                # left free for the app's own windows and the system


# Keep both the planner and IronCore on the same blending and guide geometry.
OVERLAP = 256
GUIDE_FACTOR = 8
TILED_NOTE = "full size (tiled, low memory)"
TILES_TOO_LARGE = "Not enough memory even in tiles: close other apps and retry"


class NotEnoughMemory(Exception):
    """The requested resolution does not fit. The message is written for the user."""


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
    kind = file_type(path)
    if kind in RAW_EXTS:
        import rawpy
        with rawpy.imread(str(path)) as raw:
            pixels = raw.sizes.width * raw.sizes.height
    elif kind in JPEG_EXTS | TIFF_EXTS:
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


def _largest_frame_mp(bracket, half_size):
    # A phone may switch lenses mid-bracket, and the sizes then differ.
    return max(frame_megapixels(f["path"], half_size) for f in bracket)


def estimate_mb(bracket, half_size):
    """Whole-image fusion memory in MB before the safety factor."""
    return MB_PER_FRAME_MEGAPIXEL * _largest_frame_mp(bracket, half_size) * len(bracket)


def free_mb():
    return psutil.virtual_memory().available / 2**20


def estimate_tiled_mb(megapixels, frames, tile_size):
    """Peak before the safety factor. Float RGB frames cost 12 bytes/pixel each,
    plus 16 for the RGB accumulator and feather weights. Allow 100 MB per frame
    per tile MP for copies, pyramids, the guide and OpenCV work space. At 2048px
    this predicts 1,684 and 3,138 MB vs 1,680 and 3,105 MB peak commit in the
    local 3-frame IronCore benchmarks (8.2 and 36.2 MP).
    """
    return (12 * frames + 16) * megapixels + 100 * frames * tile_size**2 / 1e6


def choose_tile_size(bracket, want_half, available_mb=None, *, overlap=OVERLAP):
    """Return 0 for whole-image fusion or the largest safe guide-aligned tile edge."""
    frames = len(bracket)
    megapixels = _largest_frame_mp(bracket, want_half)
    need = MB_PER_FRAME_MEGAPIXEL * megapixels * frames
    free = (free_mb() if available_mb is None else available_mb) - RESERVE_MB
    budget = free / SAFETY_FACTOR
    if need <= budget:
        return 0
    if want_half:
        raise NotEnoughMemory(f"Not enough free memory: this photo needs about {need * SAFETY_FACTOR / 1024:.1f} GB "
                              f"even at half size, and {max(free, 0) / 1024:.1f} GB is free. "
                              "Close other programs and try again.")
    if frames == 1:
        raise NotEnoughMemory("Not enough memory for a full-size photo: close other apps and retry")

    # Search in guide pixels. The two feather ramps must not overlap.
    low = 0
    high = isqrt(int(megapixels * 1e6)) // GUIDE_FACTOR
    while low < high:
        mid = (low + high + 1) // 2
        if estimate_tiled_mb(megapixels, frames, mid * GUIDE_FACTOR) <= budget:
            low = mid
        else:
            high = mid - 1
    edge = low * GUIDE_FACTOR
    if edge < 2 * overlap:
        raise NotEnoughMemory(TILES_TOO_LARGE)
    return edge
