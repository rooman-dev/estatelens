"""Brightness, warmth and shadows, set by hand. Each runs from -50 to 50 and 0 changes nothing.

They work on the straightened photo, before local contrast and colour strength. At 0 the photo is
returned as it is, not a copy that went through any arithmetic.
"""

import numpy as np

LIMIT = 50
BRIGHTNESS_STOPS = 1.0      # how far the middle tones move at the end of the slider
WARMTH_GAIN = 0.25          # share of red added and blue removed (in linear light) at the end
SHADOW_LIFT = 0.9           # black tones get this much more (or less) light at the end
STRIP = 512                 # rows at a time, so a 24 MP photo needs little extra memory
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def _decode(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _encode(v):
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - 0.055)


def _tables(brightness, warmth):
    """One lookup table per channel. The middle tones move; black and white stay where they are."""
    x = np.arange(256) / 255.0
    curve = x ** (2.0 ** (-BRIGHTNESS_STOPS * brightness / LIMIT))
    gains = np.array([1 + WARMTH_GAIN * warmth / LIMIT, 1.0, 1 - WARMTH_GAIN * warmth / LIMIT])
    gains /= gains @ LUMA                       # a grey keeps its brightness
    return [np.round(np.clip(_encode(_decode(curve) * gain), 0, 1) * 255).astype(np.uint8) for gain in gains]


def adjust(rgb, brightness=0, warmth=0, shadows=0):
    """An adjusted copy of an 8-bit RGB photo, or `rgb` itself when all three are 0."""
    if not (brightness or warmth or shadows):
        return rgb
    out = rgb
    if brightness or warmth:
        out = np.stack([table[rgb[:, :, c]] for c, table in enumerate(_tables(brightness, warmth))], axis=2)
    if shadows:
        # One factor for all three channels, chosen by how dark the pixel is, so its colour stays.
        x = np.arange(256) / 255.0
        factor = (1 + SHADOW_LIFT * shadows / LIMIT * (1 - x) ** 4).astype(np.float32)
        source, out = out, np.empty_like(out)
        for top in range(0, len(source), STRIP):
            rows = source[top:top + STRIP]
            luma = np.rint(rows @ LUMA).astype(np.uint8)
            out[top:top + STRIP] = np.clip(rows * factor[luma][:, :, None] + 0.5, 0, 255).astype(np.uint8)
    return out
