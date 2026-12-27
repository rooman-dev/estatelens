"""Room Light: light bulbs that can be moved around in a finished photo. No Qt here.

    shape = Shape(rgb, depth)                      where every surface is and which way it faces (small maps)
    added = light(shape, bulbs)                    how much light the bulbs add to each pixel, per colour
    photo = relight(rgb, shape, bulbs, dark)       the photo with the bulbs on and the room darkened

Positions are in shares of the photo's long side: x to the right, y down, z towards the camera. The sums are done
in linear light (as in sky_blend), where light really adds up. A bulb adds, at each pixel,

    photo colour * bulb colour * strength * facing * falloff
    facing  = max(0, (n.l + 0.3) / 1.3)            n: the surface's direction, l: towards the bulb
    falloff = 1 / (1 + (r / size) ** 2)            r: distance to the bulb

There are no shadows and no reflections: the depth says how near things are, not what is behind them.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.image_io import imread_any, write_image, writing
from processing import aeroswap, sky_blend

MAX_BULBS = 3
MAX_GAIN = 4.0                     # dark parts never get more than this many times their own light: it is mostly noise
GAIN_KNEE = 3.0                    # from here the gain bends softly towards MAX_GAIN, so no outline shows
SHOULDER = 0.50                    # linear light: from here added light rolls off ...
WHITE = 0.85                       # ... towards this, a light grey-white (237 of 255). Brighter pixels stay as they are
WRAP = 0.3                         # light also reaches a little around a surface's edge, as in a real room
DEPTH_RANGE = (2, 98)              # percentiles of the depth that become 0 (far) and 1 (near)
DEEP = 0.6                         # how deep the room is, far to near, in long sides of the photo
SHAPE_EDGE = 1200                  # px: long side of the maps of where surfaces are
SMOOTH = 0.008                     # radius of the smoothing, share of the long side
SAME_THING = 0.05                  # brightness steps well above this (0-1) are edges the smoothing stops at
STRIP = 128                        # rows done at a time: small enough to stay in the processor's own memory

# Colour of a glowing body (CIE 1931, as linear sRGB with red = 1); 6500 K is the photo's own white.
_KELVIN = (2700, 3000, 3500, 4000, 4500, 5000, 5500, 6500)
_GREEN = (0.397, 0.456, 0.552, 0.638, 0.708, 0.776, 0.838, 1.0)
_BLUE = (0.095, 0.147, 0.250, 0.366, 0.491, 0.617, 0.745, 1.0)


@dataclass
class Bulb:
    x: float = 0.5                 # share of the photo's width
    y: float = 0.35                # share of its height
    near: float = 0.4              # 0: at the far wall, 1: as near as the nearest thing
    strength: float = 3.0
    size: float = 0.25             # how far the light reaches, in long sides of the photo
    kelvin: float = 3500


def colour(kelvin):
    return np.float32([1.0, np.interp(kelvin, _KELVIN, _GREEN), np.interp(kelvin, _KELVIN, _BLUE)])


# ---------------------------------------------------------------- where the surfaces are

def _smooth(image, guide, radius, eps):
    """Guided filter (He, Sun, Tang 2013): averages `image`, but not across the edges of `guide`."""
    size = (2 * radius + 1, 2 * radius + 1)

    def mean(values):
        return cv2.blur(values, size, borderType=cv2.BORDER_REFLECT)
    middle, average = mean(guide), mean(image)
    slope = (mean(guide * image) - middle * average) / (mean(guide * guide) - middle * middle + eps)
    return mean(slope) * guide + mean(average - slope * middle)


def _slope(values, axis):
    """Change per pixel. At the edge of a thing the calmer side counts, so the jump to what is behind it does
    not look like a steep surface."""
    step = np.diff(values, axis=axis)
    first, last = (step[:1], step[-1:]) if axis == 0 else (step[:, :1], step[:, -1:])
    before, after = np.concatenate((first, step), axis), np.concatenate((step, last), axis)
    return np.where(before * after > 0, np.where(np.abs(before) < np.abs(after), before, after), 0).astype(np.float32)


class Shape:
    """Small maps of a photo: `near` (0 far, 1 near) and the surface direction `nx, ny, nz`."""

    def __init__(self, rgb, depth, edge=SHAPE_EDGE):
        height, width = rgb.shape[:2]
        scale = min(1.0, edge / max(height, width))
        size = (max(2, round(width * scale)), max(2, round(height * scale)))
        depth = depth.astype(np.float32)
        low, high = np.percentile(depth, DEPTH_RANGE)
        near = (cv2.resize(depth, size, interpolation=cv2.INTER_LINEAR) - low) / max(high - low, 1e-6)
        small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        guide = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        radius = max(2, round(SMOOTH * max(size)))
        near = _smooth(near, guide, radius, SAME_THING ** 2)
        steep = DEEP * max(size)                    # one step of `near` is this many pixels towards the camera
        nx = _smooth(-steep * _slope(near, 1), guide, radius, SAME_THING ** 2)
        ny = _smooth(-steep * _slope(near, 0), guide, radius, SAME_THING ** 2)
        self._set(np.clip(near, 0, 1), nx, ny, np.ones_like(nx))

    def _set(self, near, nx, ny, nz):
        length = np.sqrt(nx * nx + ny * ny + nz * nz)
        self.near, self.nx, self.ny, self.nz = near, nx / length, ny / length, nz / length
        self.height, self.width = near.shape

    def resized(self, width, height):
        """The same maps for a photo of this size (the preview)."""
        other = object.__new__(Shape)
        way = cv2.INTER_AREA if width < self.width else cv2.INTER_LINEAR
        other._set(*(cv2.resize(m, (width, height), interpolation=way) for m in (self.near, self.nx, self.ny, self.nz)))
        return other


# ---------------------------------------------------------------- light

def limit(gain):
    """Added light, in times the photo's own, kept so that the total stays under MAX_GAIN."""
    knee, room = GAIN_KNEE - 1, MAX_GAIN - GAIN_KNEE
    return np.minimum(gain, knee) + room * (1 - cv2.exp(np.minimum(knee - gain, 0) / room))


def bulb_light(shape, bulb, rows=slice(None)):
    """facing * falloff of one bulb: 0-1, one number per pixel of these rows."""
    side = max(shape.height, shape.width)
    x = (bulb.x * shape.width - np.arange(shape.width, dtype=np.float32) - 0.5) / side
    y = ((bulb.y * shape.height - np.arange(shape.height, dtype=np.float32)[rows] - 0.5) / side)[:, None]
    x, y = x.astype(np.float32), y.astype(np.float32)
    z = np.float32(DEEP) * (np.float32(bulb.near) - shape.near[rows])
    square = z * z + (x * x + y * y)
    facing = (shape.nx[rows] * x + shape.ny[rows] * y + shape.nz[rows] * z) / cv2.sqrt(square + np.float32(1e-9))
    return np.maximum(0, (facing + np.float32(WRAP)) * np.float32(1 / (1 + WRAP))) / (1 + square * np.float32(1 / bulb.size ** 2))


def light(shape, bulbs, rows=slice(None)):
    """What the bulbs add to each pixel of these rows, in times its own light: one map per colour (R, G, B)."""
    total = [0.0, 0.0, 0.0]
    for bulb in bulbs[:MAX_BULBS]:
        reached = bulb_light(shape, bulb, rows)
        for n, share in enumerate(colour(bulb.kelvin) * np.float32(bulb.strength)):
            total[n] = total[n] + reached * share
    most = np.maximum(np.maximum(total[0], total[1]), total[2])
    if most.max() <= GAIN_KNEE - 1:
        return total
    share = limit(most) / np.maximum(most, np.float32(1e-6))               # one factor, so the colour stays
    return [one * share for one in total]


def _roll_off(own, added):
    """own + added, bending softly below WHITE. A pixel that is already brighter than that keeps its value."""
    whole = own + added
    base = np.maximum(own, np.float32(SHOULDER))
    room = np.maximum(np.float32(WHITE) - base, np.float32(1e-6))
    return np.minimum(whole, base + room * (1 - cv2.exp(np.minimum(base - whole, 0) / room)))


def _light_values(dark):
    """Linear light of the values 0-255 of R, G and B, darkened as aeroswap.darken does it. That one rounds to 256
    levels, which the bulbs would then stretch into visible steps, so here its factors are used without rounding."""
    values = np.arange(256, dtype=np.float32) / 255
    if dark <= 0:
        return [sky_blend.to_linear(np.arange(256))] * 3
    return [np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)
            for v in (values * factor for factor in aeroswap.night_factors(dark))]


_TO_SRGB = sky_blend.to_srgb(np.arange(65536, dtype=np.float32) / 65535)   # a table is ten times as fast


def relight(rgb, shape, bulbs, dark=0.0):
    """The photo with the bulbs on. `dark`: 0-1, how far the room is darkened first. The input is not changed."""
    bulbs = [bulb for bulb in bulbs if bulb.strength > 0]
    if not bulbs:
        return aeroswap.darken(rgb, dark) if dark > 0 else rgb.copy()
    height, width = rgb.shape[:2]
    same = (shape.height, shape.width) == (height, width)
    maps = None if same else [cv2.resize(one, (width, height), interpolation=cv2.INTER_LINEAR) for one in light(shape, bulbs)]
    values, result = _light_values(dark), np.empty_like(rgb)

    def work(y, end):
        added = light(shape, bulbs, slice(y, end)) if same else [one[y:end] for one in maps]
        channels = []
        for channel, one, table in zip(cv2.split(rgb[y:end]), added, values):
            own = cv2.LUT(channel, table)
            bright = _roll_off(own, own * one)
            channels.append(_TO_SRGB[(bright * 65535 + np.float32(0.5)).astype(np.uint16)])
        result[y:end] = cv2.merge(channels)
    sky_blend.each(work, [(y, min(y + STRIP, height)) for y in range(0, height, STRIP)])
    return result


# ---------------------------------------------------------------- saving

def version_path(photo):
    """A free name for a new version: name_light.jpg, then name_2_light.jpg... Never one that exists."""
    photo = Path(photo)
    path, n = photo.with_name(photo.stem + "_light.jpg"), 2
    while path.exists():
        path, n = photo.with_name(f"{photo.stem}_{n}_light.jpg"), n + 1
    return path


def save_version(photo, shape, bulbs, dark=0.0):
    """Light the photo at full size and write it to a new file. Returns its path.

    Only the pixels are written, so the new file has no location (or any other camera tag), like a sky version.
    """
    bgr = imread_any(photo, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("The finished photo can't be read. It may have been moved or deleted.")
    result = relight(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), shape, bulbs, dark)
    path = version_path(photo)
    with writing(path):
        open(path, "xb").close()                    # taken at once: another window can't choose the same name
    try:
        write_image(path, cv2.cvtColor(result, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path
