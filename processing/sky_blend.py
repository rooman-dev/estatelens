"""Put a new sky behind trees and rooflines without halos (used by aeroswap.replace_sky).

A pixel at the edge of a leaf is a mixture: part old sky, part leaf. Pasting new sky over it with
a soft mask leaves the old sky's light in the pixel, which shows as a pale rim. Here every pixel is

    old pixel = c * old sky + leaf        (c: how much of the pixel is sky, 0-1)
    new pixel = c * new sky + leaf

which is the same as recolouring the pixel by the ratio new sky / old sky, weighted by the share
of its light that came from the sky. A dark leaf holds no sky light, so it stays dark.
Mixing happens in the lens, so the sums are done in linear light, not in sRGB values.

    open_sky(prob, faint)                  mask probabilities with sky-coloured glass etc. removed
    Edges(rgb, prob, alpha, faint)         old sky colour, leaf floor and foliage map (small copies)
    coverage(rgb, prob, alpha, edges)      c, full size
    match_photo(sky, rgb, cover, ...)      the photo's own blur and noise, and a paler horizon
    recolour(rgb, lit, sky, cover, edges)  the new photo
    halo_share(...), spill_share(...)      the two checks for photos the model is unsure about
"""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

WORK_EDGE = 1800                   # the slowly varying maps are made on a copy this long
# The model is nearly silent, not silent, about sky seen through a tree crown: 0.01-0.1 in the garden
# photo, against 0.000 on buildings and on a white wall seen through ferns.
FAINT_SKY = (0.006, 0.02)          # used for photos full of branches
CLEAR_FAINT = (0.016, 0.035)       # other photos: a pale wall behind a bush can reach 0.016
SURE = 0.95
SKY_LIKE = (0.70, 0.90)            # share of the local sky's light (weakest colour) that counts as open sky
LEAF_EDGE = 0.47                   # brightness step beside a leaf, share of the sky: leaves 0.63+, clouds 0.31
LEAF_WINDOW = 15                   # px on the work copy: thin dark detail is narrower than this
LEAF_DARKER = 0.40                 # ... and this much darker than the sky beside it
LEAF_DENSITY = (0.06, 0.16)        # share of the neighbourhood that is such detail: none .. foliage
BLACK = 0.22                       # share of the sky's light: the dark parts every tree has
BLACK_PART = (0.01, 0.05)          # how much of the neighbourhood they fill: a hill .. a tree
SOLID_CALM = 0.12                  # a wall's light varies less than this (share of the sky's) between neighbours
TOO_BRIGHT = 1.25                  # ... or it is this much brighter than the sky
GAP_REACH = 7                      # px on the work copy: how far a doubtful pixel may be from a real gap
GAP_LIGHT = (0.66, 0.78)           # the gap's share of the sky's light: no gap .. a gap
VEIL = (0.30, 0.60)                # the model's probability: no sky .. sky, away from leaves
TWIG = (0.20, 0.80)                # share of the sky's light: a twig .. sky
FAINT_MARK = 0.3                   # how much darker such a mark may be
OTHER_HUE = (0.12, 0.22)           # spread between the colours' shares of the sky, relative
GAP_REACH_TREES = 12               # the same in a photo full of branches
GLOW_REACH = 14                    # px on the work copy: how wide the merge's glow above a roof can be
GLOW_EDGE = 13.0                   # it fades into the sky more softly than this; a white trim does not
GLOW_LIGHT = 0.42                  # and it is nearly white (linear light), unlike a hill under a dull sky
GLOW_PROB = 0.04                   # the model is unsure there, but not certain of the opposite
SPECK = 7                          # px on the work copy: smaller dots floating in clear sky are sky
FULL_SKY = 0.92                    # coverage read above this is sky with noise on it
MAX_FLOOR = 0.45                   # leaves are never assumed to be brighter than this share of the sky
STRIP = 512
THREADS = 4                        # tiles don't overlap, so the order they finish in changes nothing
TILE = 256                         # px: tiles of clear sky or solid building are skipped

HORIZON_LIFT = 0.10                # how far the sky moves toward white at the horizon
SHARP = 0.8                        # px: the edge blur of a sharp photo, which needs no blur in the sky
RIM = 3                            # px at 1800: how close to the new sky a pale rim is looked for
NIGHT_RIM = 1.5                     # width of the strip that Night look evens out, on the small copy
RIM_LIGHT = 18                     # grey levels brighter than the new sky ...
RIM_DARK = 45                      # ... and than the dark detail beside it


_v = np.arange(256, dtype=np.float32) / 255
_TO_LINEAR = np.where(_v <= 0.04045, _v / 12.92, ((_v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def to_linear(rgb):
    """uint8 sRGB -> float32 light, 0-1."""
    return _TO_LINEAR[rgb]


def to_srgb(light):
    light = np.clip(light, 0, 1)
    v = np.where(light <= 0.0031308, light * 12.92, 1.055 * np.maximum(light, 1e-6) ** (1 / 2.4) - 0.055)
    return np.rint(v * 255).astype(np.uint8)


def low(image):
    """Smallest of the three colours of each pixel (much faster than .min(axis=2))."""
    a, b, c = cv2.split(image)
    return cv2.min(cv2.min(a, b), c)


def high(image):
    a, b, c = cv2.split(image)
    return cv2.max(cv2.max(a, b), c)


def each(work, boxes):
    """Run work(*box) for every box on a few threads (numpy and OpenCV let threads run side by side)."""
    boxes = list(boxes)
    if len(boxes) < 2:
        for box in boxes:
            work(*box)
        return
    with ThreadPoolExecutor(THREADS) as pool:
        for _ in pool.map(lambda box: work(*box), boxes):    # reading the results passes errors on
            pass


def strips(height):
    return [(y, min(y + STRIP // 2, height)) for y in range(0, height, STRIP // 2)]


def _tiles(active):
    """Boxes (y, y end, x, x end) that hold at least one `active` pixel, joined along each row."""
    height, width = active.shape
    for y in range(0, height, TILE):
        end = min(y + TILE, height)
        columns = np.flatnonzero(active[y:end].any(axis=0))
        used = np.unique(columns // TILE)
        for run in np.split(used, np.flatnonzero(np.diff(used) > 1) + 1):
            if run.size:
                yield y, end, int(run[0]) * TILE, min((int(run[-1]) + 1) * TILE, width)


def ramp(x, limits):
    t = np.clip((x - limits[0]) / (limits[1] - limits[0]), 0, 1)
    return t * t * (3 - 2 * t)


def open_sky(prob, faint=CLEAR_FAINT):
    """`prob` with every patch that is not joined to the sky at the photo's edge set to 0.

    A window, a car roof or a white wall can look like sky to the model. Such a patch is an island:
    not even a faint probability connects it to the real sky, while sky behind branches is connected.
    """
    joined = cv2.morphologyEx((prob > faint[0]).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels = cv2.connectedComponents(joined, connectivity=8)
    if count <= 2:
        return prob
    rim = max(1, round(0.02 * max(prob.shape)))              # the model fades out at the very edge
    keep = np.zeros(count, bool)
    for side in (np.s_[:rim], np.s_[:, :rim], np.s_[:, -rim:]):
        keep[np.unique(labels[side][prob[side] > 0.5])] = True
    keep[0] = False
    if not keep.any():
        return prob
    return np.where(keep[labels], prob, 0).astype(prob.dtype)


def _spread(values, weight, sigmas):
    """Weighted local mean, from the smallest neighbourhood that has enough weight in it."""
    height, width = weight.shape
    stack = np.dstack([values * weight[:, :, None], weight]).astype(np.float32)
    total = cv2.sumElems(stack)
    whole = np.array(total[:3], np.float32) / max(total[3], 1e-6)
    out, have = np.zeros((height, width, 3), np.float32), np.zeros((height, width), np.float32)
    for sigma in sigmas:
        if have.min() >= 1:
            return out                                      # every pixel already has its answer
        shrink = max(1, int(sigma / 4))                     # a wide blur needs no detail: do it on a tiny copy
        size = (max(1, width // shrink), max(1, height // shrink))
        soft = cv2.resize(stack, size, interpolation=cv2.INTER_AREA) if shrink > 1 else stack
        soft = cv2.GaussianBlur(soft, (0, 0), sigma / shrink)
        if shrink > 1:
            soft = cv2.resize(soft, (width, height), interpolation=cv2.INTER_LINEAR)

        def add(y, end, soft=soft):
            w = soft[y:end, :, 3]
            part = (1 - have[y:end]) * np.minimum(w * 20, 1)     # 5% of the neighbourhood is enough
            out[y:end] += soft[y:end, :, :3] * (part / np.maximum(w, 1e-6))[:, :, None]
            have[y:end] = np.minimum(have[y:end] + part, 1)

        each(add, strips(height))
    return out + whole * (1 - have)[:, :, None]


class Edges:
    """Slowly varying maps on a small copy, read back in strips at full size."""

    def __init__(self, rgb, prob, alpha, faint=CLEAR_FAINT):
        self.shape, self.faint = prob.shape, faint
        scale = min(1.0, WORK_EDGE / max(prob.shape))
        size = (max(1, round(prob.shape[1] * scale)), max(1, round(prob.shape[0] * scale)))
        small = to_linear(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA))
        p = cv2.resize(prob, size, interpolation=cv2.INTER_AREA)
        a = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
        unit = max(size) / WORK_EDGE
        k = max(3, 2 * round(LEAF_WINDOW * unit / 2) + 1)
        light = small.mean(axis=2)
        closed = cv2.morphologyEx(light, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        # Thin dark detail in front of something as bright as the sky (so not the tiles of a roof).
        sky_level = _spread(small, (p > SURE).astype(np.float32) + 1e-6, (40 * unit, 200 * unit)).mean(axis=2)
        # The solid thing beside a clean edge (a wall, a roof), taken from just past the soft pixels.
        # It depends on nothing below, so it is worked out at the same time.
        solid = cv2.erode((a < 0.02).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        pool = ThreadPoolExecutor(1)
        front = pool.submit(_spread, small, solid, (2 * unit, 5 * unit, 20 * unit))
        pool.shutdown(wait=False)
        thin = ((closed - light) > LEAF_DARKER * closed) & (closed > 0.6 * sky_level)
        # Leaves have sharp outlines. Dark blue sky between white clouds is as dark, but its edges are soft.
        jump = cv2.dilate(light, np.ones((3, 3), np.uint8)) - light
        jump = cv2.dilate(jump, np.ones((5, 5), np.uint8))
        thin &= jump > LEAF_EDGE * closed
        twig = cv2.GaussianBlur(cv2.dilate(thin.astype(np.float32), np.ones((5, 5), np.uint8)), (0, 0), 1)
        allowed = ramp(p, faint)
        density = cv2.GaussianBlur((thin & (p > faint[0])).astype(np.float32), (0, 0), 14 * unit)
        foliage = ramp(density, LEAF_DENSITY)
        # Old sky colour: first from what is surely sky, then again with the gaps that look like it.
        sure = ((p > SURE) & ~cv2.dilate(thin.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool))
        if not sure.any():
            sure = p >= p.max() * 0.99
        old = _spread(small, sure.astype(np.float32), (6 * unit, 24 * unit, 96 * unit, 300 * unit))
        # Gaps between leaves add their own brightness (the merge makes sky glow beside dark things),
        # each trusted as far as the model does. Otherwise a pale wall would vote for itself.
        share = low(small / np.maximum(old, 1e-3))
        gaps = np.maximum(sure.astype(np.float32), ramp(share, SKY_LIKE) * foliage * p * p)
        old = _spread(small, gaps, (4 * unit, 12 * unit, 40 * unit, 160 * unit, 400 * unit))
        ratio = small / np.maximum(old, 1e-3)
        share, most = low(ratio), high(ratio)
        # A smooth area darker than the sky is a wall or roof behind the leaves: in a mixture of leaves
        # and sky neighbouring pixels always differ. One brighter than the sky is a wall in the sun.
        near = np.ones((max(3, 2 * round(2 * unit) + 1),) * 2, np.uint8)
        calm = cv2.morphologyEx(np.minimum(share, 1.5), cv2.MORPH_GRADIENT, near) < SOLID_CALM
        solid = calm & (p < 0.6) & ((share < SKY_LIKE[1]) | (most > TOO_BRIGHT))
        wall = cv2.morphologyEx(solid.astype(np.uint8), cv2.MORPH_OPEN, near)
        wall = cv2.GaussianBlur(cv2.dilate(wall, near).astype(np.float32), (0, 0), unit)
        share = np.minimum(share, 1)
        # A tree against the sky always has almost black parts. A sunlit rocky hill, just as busy, has none.
        dark = cv2.GaussianBlur((share < BLACK).astype(np.float32), (0, 0), 14 * unit)
        foliage = foliage * ramp(dark, BLACK_PART)
        # Where the model is doubtful there must be a real gap close by, about as bright as the sky.
        # The pale wall behind a palm never gets that bright.
        reach = 2 * round((GAP_REACH_TREES if faint is FAINT_SKY else GAP_REACH) * unit) + 1
        best = cv2.dilate(cv2.medianBlur(share.astype(np.float32), 3),
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)))
        gap = np.maximum(ramp(cv2.GaussianBlur(best, (0, 0), 2 * unit), GAP_LIGHT), ramp(p, (0.4, 0.8)))
        wall = np.maximum(wall, 1 - gap).astype(np.float32)
        floor = cv2.erode(share, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        floor = np.minimum(cv2.GaussianBlur(floor, (0, 0), k / 2), MAX_FLOOR)
        clear = cv2.GaussianBlur((calm & (p > 0.9)).astype(np.float32), (0, 0), unit)      # open sky, no leaves in it
        self.maps = {"twig": twig, "clear": clear, "old": old.astype(np.float32), "front": front.result().astype(np.float32),
                     "floor": floor.astype(np.float32), "foliage": (foliage * allowed).astype(np.float32),
                     "wall": wall, "allowed": allowed.astype(np.float32)}

    def darken(self, factors):
        """Night look: the colours of the old sky and of the house as they are in the darkened photo.
        `factors`: what its R, G and B values are multiplied by (sRGB values, not light)."""
        for name in ("old", "front"):
            light = np.clip(self.maps[name], 0, 1)
            value = np.where(light <= 0.0031308, light * 12.92, 1.055 * np.maximum(light, 1e-6) ** (1 / 2.4) - 0.055) * factors
            self.maps[name] = np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4).astype(np.float32)

    def strip(self, name, top, bottom, left=0, right=None):
        small = self.maps[name]
        height, width = self.shape
        sy, sx = small.shape[0] / height, small.shape[1] / width
        matrix = np.float32([[sx, 0, (left + 0.5) * sx - 0.5], [0, sy, (top + 0.5) * sy - 0.5]])
        return cv2.warpAffine(small, matrix, ((right or width) - left, bottom - top), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)


def coverage(rgb, prob, alpha, edges, strength=None):
    """How much of each pixel is sky, 0-1, full size.

    In foliage it is read from the pixel itself: a pixel can't hold more sky than its weakest colour
    allows (leaves reflect little blue), and the leaves' own darkness is taken off. Along a clean
    edge it is where the pixel lies between the colours on the two sides.
    `strength`: aeroswap.edge_strength(rgb), if it is already known.
    """
    out = alpha.astype(np.float32).copy()
    ends = cv2.dilate((alpha > 0.5).astype(np.uint8), np.ones((7, 7), np.uint8)) \
        - cv2.erode((alpha > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8))
    # Away from edges and leaves the mask already is the answer: 0, or 1 where the model agrees.
    leafy = np.vstack([edges.strip("foliage", y, min(y + STRIP, len(rgb))) > 0 for y in range(0, len(rgb), STRIP)])
    decided = (alpha <= 0) | ((alpha >= 0.98) & (prob >= 0.7))
    out[decided & (alpha > 0)] = 1
    def read_tile(y, end, x, stop):
        box = np.s_[y:end, x:stop]
        prob_, alpha_ = prob[box], alpha[box]
        light = to_linear(rgb[box])
        old = np.maximum(edges.strip("old", y, end, x, stop), 1e-3)
        front, a = edges.strip("front", y, end, x, stop), alpha_
        # Clean edges, only where the two sides differ enough to tell them apart.
        gap = old - front
        length = (gap * gap).sum(axis=2)
        between = np.clip(((light - front) * gap).sum(axis=2) / np.maximum(length, 1e-6), 0, 1)
        clear = ramp(length / np.maximum((old * old).sum(axis=2), 1e-6), (0.03, 0.15))
        rim = (ends[box] > 0) & (prob_ > edges.faint[0])
        # Half-believed sky on a hill or a wall would leave a veil there: decide one way or the other.
        a = np.where(a < 0.9, a * ramp(prob_, VEIL), a)
        a = np.where(rim, a * (1 - clear) + between * clear, a)
        # Foliage.
        ratio = light / old
        share = low(ratio)
        floor = edges.strip("floor", y, end, x, stop)
        read = np.clip((share - floor) / np.maximum(FULL_SKY - floor, 0.1), 0, 1)
        walls = 1 - np.clip(edges.strip("wall", y, end, x, stop), 0, 1)
        read = np.maximum(read * walls, ramp(edges.strip("clear", y, end, x, stop), (0.6, 0.95)))
        # Leaves and shade dim all colours of the sky alike: a different colour balance is something else.
        most = high(ratio)
        hue = 1 - ramp((most - share) / np.maximum(most, 1e-3), OTHER_HUE)
        hue = np.maximum(hue, ramp(prob_, (0.6, 0.9)))
        read *= hue
        a = np.where(alpha_ < 0.9, a * walls * hue, a)
        # A lone twig, where the mask is only fairly sure: no more sky than the pixel has light for.
        twig = np.clip(edges.strip("twig", y, end, x, stop) * 1.5, 0, 1)
        a = np.where(alpha_ < 0.98, a * (1 - twig) + np.minimum(a, ramp(share, TWIG)) * twig, a)
        leaves = edges.strip("foliage", y, end, x, stop)
        c = a * (1 - leaves) + read * leaves
        # Faint marks where the model is sure of sky and there are no leaves: sharpening, not things.
        out[box] = np.minimum(c / (1 - FAINT_MARK * (1 - leaves) * ramp(prob_, (0.3, 0.7))), 1)

    each(read_tile, _tiles(leafy | (ends > 0) | ~decided))
    _add_glow(out, rgb, prob, edges, strength)
    # Dots beside a roofline (sharpening and merging leave them there) are not things in the sky.
    limit = SPECK * max(1.0, max(prob.shape) / WORK_EDGE)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((out < 0.6).astype(np.uint8), connectivity=8)
    small = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) < limit
    small[0] = False
    for y in range(0, len(rgb), STRIP):
        end = min(y + STRIP, len(rgb))
        dots = small[labels[y:end]] & (prob[y:end] > 0.5) & (edges.strip("foliage", y, end) < 0.5)
        out[y:end][dots] = 1
    return out


def _add_glow(cover, rgb, prob, edges, strength=None):
    """Mark the glow above a dark roof as sky, in place.

    Merging exposures leaves the sky brighter just above a dark edge. The model stops short of that
    strip, which then stays behind as a white line. The strip is at least as bright as the sky, thin,
    and fades into it without an edge. A white trim or wall has a sharp edge toward the sky.
    """
    from processing.aeroswap import edge_strength

    unit = max(1.0, max(prob.shape) / WORK_EDGE)
    reach = 2 * round(GLOW_REACH * unit) + 1
    sure = (cover > 0.9).astype(np.uint8)
    near = cv2.dilate(sure, np.ones((reach, reach), np.uint8)).astype(bool) & (cover < 0.98) & (prob > GLOW_PROB)
    if not near.any():
        return
    bright = np.zeros(prob.shape, bool)
    def mark(y, end, x, stop):
        light = to_linear(rgb[y:end, x:stop])
        share = light / np.maximum(edges.strip("old", y, end, x, stop), 1e-3)
        weakest, strongest = low(share), high(share)
        leaves = edges.strip("foliage", y, end, x, stop) > 0.5
        bright[y:end, x:stop] = (near[y:end, x:stop] & (low(light) > GLOW_LIGHT) & (weakest > 0.93)
                                 & (strongest - weakest < OTHER_HUE[0] * strongest) & ~leaves)

    each(mark, _tiles(near))
    if not bright.any():
        return
    soft = (edge_strength(rgb) if strength is None else strength) < GLOW_EDGE
    _count, labels = cv2.connectedComponents(((bright & soft) | (sure > 0)).astype(np.uint8), connectivity=4)
    joined = np.zeros(labels.max() + 1, bool)
    joined[np.unique(labels[sure > 0])] = True
    joined[0] = False
    glow = (joined[labels] & bright).astype(np.uint8)
    # Its last pixels lie on the roof's own edge, which counted as "not soft".
    size = 2 * round(2.5 * unit) + 1
    glow = cv2.dilate(glow, np.ones((size, size), np.uint8)).astype(bool) & bright
    # Specks left inside the strip.
    whole = cv2.morphologyEx((glow | (cover > 0.9)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    glow |= whole.astype(bool) & near & bright
    cover[glow] = 1
    # And the half-covered pixel between them.
    rim = cv2.dilate(glow.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~glow & (cover < 0.5)
    cover[rim] = np.maximum(cover[rim], 0.5)


def recolour(rgb, lit, sky, cover, edges):
    """The photo with the sky's part of every pixel exchanged. `lit`: `rgb` after match_lighting().

    Never brighter than the brighter of the old pixel and the new sky, so nothing can glow.
    """
    whole = cover >= 1
    out = lit.copy()
    cv2.copyTo(sky, whole.astype(np.uint8), out)               # nothing of the photo is left in these
    def blend(y, end, x, stop):
        box = np.s_[y:end, x:stop]
        c = cover[box][:, :, None]
        touched = (c > 0) & (c < 1)
        light, old, new = to_linear(rgb[box]), edges.strip("old", y, end, x, stop), to_linear(sky[box])
        front = edges.strip("front", y, end, x, stop)
        relit = np.clip(to_linear(lit[box]) / np.maximum(light, 1e-3), 0.5, 2)
        rest = np.minimum(np.maximum(light - c * old, 0), (1 - c) * np.maximum(light, front)) * relit
        mixed = np.minimum(c * new + rest, np.maximum(light * relit, new))
        np.copyto(out[box], to_srgb(mixed), where=touched)

    each(blend, _tiles((cover > 0) & ~whole))
    return out


def dim_rim(image, sky, cover, edges):
    """Night look: take the light off the last pixels of the house beside the new sky, in place.

    They hold a trace of the bright old sky. By day nobody sees it; against a black sky it is a white line.
    Such a pixel gets no brighter than the solid thing next to it, or than the new sky if that is brighter.
    """
    reach = 2 * round(NIGHT_RIM * max(1.0, max(cover.shape) / WORK_EDGE)) + 1
    beside = cv2.dilate((cover > 0.5).astype(np.uint8), np.ones((reach, reach), np.uint8)).astype(bool) & (cover < 1)

    def dim(y, end, x, stop):
        box = np.s_[y:end, x:stop]
        light = to_linear(image[box])
        limit = np.maximum(edges.strip("front", y, end, x, stop).mean(axis=2), to_linear(sky[box]).mean(axis=2))
        share = limit / np.maximum(light.mean(axis=2), 1e-6)
        np.copyto(image[box], to_srgb(light * np.minimum(share, 1)[:, :, None]), where=(beside[box] & (share < 1))[:, :, None])

    each(dim, _tiles(beside))


def edge_blur(rgb):
    """The photo's own blur at its sharpest edges, in pixels (compares the edges with a blurred copy)."""
    height, width = rgb.shape[:2]
    y, x = max(0, height // 2 - 1000), max(0, width // 2 - 1000)
    grey = cv2.cvtColor(rgb[y:y + 2000, x:x + 2000], cv2.COLOR_RGB2GRAY).astype(np.float32)

    def slope(image):
        return cv2.magnitude(cv2.Sobel(image, cv2.CV_32F, 1, 0), cv2.Sobel(image, cv2.CV_32F, 0, 1)) / 8

    before, after = slope(grey), slope(cv2.GaussianBlur(grey, (0, 0), 1.5))
    sharp = before > max(10.0, float(np.percentile(before, 98)))
    if sharp.sum() < 50:
        return 0.0                                           # nothing with an edge to measure
    ratio = float(np.median(before[sharp] / np.maximum(after[sharp], 1e-3)))
    return min(1.5 / np.sqrt(max(ratio * ratio - 1, 0.05)), 4.0)


def _noise(grey, mask):
    """Standard deviation of the pixel-to-pixel noise under `mask`; the median ignores real detail."""
    fine = grey - cv2.GaussianBlur(grey, (0, 0), 1.5)
    return 1.4826 * float(np.median(np.abs(fine[mask]))) if mask.sum() > 200 else 0.0


def match_photo(sky, rgb, cover, horizon, lift=HORIZON_LIFT):
    """`sky` with the blur and noise of the photo, and slightly paler toward row `horizon`.

    The noise is made from a fixed seed, so the same photo always gives the same file.
    """
    blur = edge_blur(rgb)
    if blur > SHARP:
        sky = cv2.GaussianBlur(sky, (0, 0), float(np.sqrt(blur * blur - SHARP * SHARP)))
    block = np.s_[:min(len(rgb), max(200, horizon), 1500)]
    grey = [cv2.cvtColor(i[block], cv2.COLOR_RGB2GRAY).astype(np.float32) for i in (rgb, sky)]
    clear = cover[block] > 0.99
    missing = np.sqrt(max(_noise(grey[0], clear) ** 2 - _noise(grey[1], clear) ** 2, 0))
    if missing < 0.3 and not lift:
        return sky
    random = np.random.default_rng(0)
    out = sky.copy()
    used = np.flatnonzero(cover.any(axis=1))
    rows = [(y, min(y + STRIP, len(sky))) for y in range(0, int(used[-1]) + 1 if used.size else 0, STRIP)]
    # Drawn in order, before the threads start: the same photo must always give the same noise.
    grain = {y: random.normal(0, min(missing, 8), (end - y, sky.shape[1])).astype(np.float32)
             for y, end in rows} if missing >= 0.3 else {}

    def finish(y, end):                                     # nothing below the sky is ever seen
        part = sky[y:end].astype(np.float32)
        t = np.clip(np.arange(y, end, dtype=np.float32) / max(horizon, 1), 0, 1)[:, None, None]
        part += (255 - part) * lift * t * t
        if grain:
            part += grain.pop(y)[:, :, None]
        out[y:end] = np.clip(np.rint(part), 0, 255)

    each(finish, rows)
    return out


def halo_share(image, sky, cover):
    """Share of the pixels beside the new sky that form a pale rim: brighter than both sides."""
    unit = max(1.0, max(cover.shape) / WORK_EDGE)
    reach = np.ones((2 * round(RIM * unit) + 1,) * 2, np.uint8)
    grey, new = (cv2.cvtColor(i, cv2.COLOR_RGB2GRAY) for i in (image, sky))
    beside = cv2.dilate((cover > 0.9).astype(np.uint8), reach).astype(bool) & (cover < 0.9)
    if not beside.any():
        return 0.0
    rim = (cv2.subtract(grey, new) > RIM_LIGHT) & (cv2.subtract(grey, cv2.erode(grey, reach)) > RIM_DARK)
    return float((rim & beside).sum() / beside.sum())


def spill_share(prob, cover, faint):
    """Share of the pixels the model is sure are not sky that would get new sky (edges excluded)."""
    reach = 2 * round(RIM * max(1.0, max(cover.shape) / WORK_EDGE)) + 1
    house = cv2.erode((prob < faint[0]).astype(np.uint8), np.ones((reach, reach), np.uint8)).astype(bool)
    return float((cover[house] > 0.1).mean()) if house.any() else 0.0
