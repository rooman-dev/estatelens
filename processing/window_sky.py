"""Try a new sky behind the window glass of an indoor photo. A preview only: it never runs by itself.

    find_glass(lined_up)               where daylight comes in, from the darkest exposure of the bracket
    darkest_exposure(bracket)          that exposure, read from its RAW file
    replace_window_sky(rgb, dark, ...) -> aeroswap.SkyResult

AeroSwap was taught on outdoor photos and calls ceilings and plain walls sky, so indoors it can't be asked
about the whole photo. The darkest exposure answers a simpler question first: outdoors is so much brighter
that only the glass is lit in it, and ceilings, curtains and window bars are black. AeroSwap then looks at
each lit window on its own, and only its sky inside the glass is changed. The room's light stays as it is.
"""


import cv2
import numpy as np
import rawpy

from core.image_io import file_type
from core.prototype import RAW_EXTS, brightness, is_pair, one_lens
from processing import aeroswap, sky_blend, sky_presets

WORK_EDGE = 1800                 # the dark frame is lined up with the photo at this size
LIT = 0.0025                     # light (linear, 0-1) of the darkest exposure that counts as daylight ...
OUTSHINES = 3.0                  # ... if it is also this many times the light of the middling part of the room
MIN_WINDOW = 0.004               # share of the photo; smaller lit things are lamps and reflections
BARS = 0.04                      # bars this wide (share of the long edge) don't divide a window
MIN_SKY = aeroswap.MIN_SKY_FRACTION     # share of the photo, as outdoors: smaller "skies" were a neighbour's wall
MIN_AGREED = 0.6                 # share of the area found that AeroSwap itself must call sky
DIM_PANE = 0.2                   # a side pane may be this much darker than the main one (dust, reflections)
SHIFT = 0.013                    # the camera moves between exposures: bars may be this far off (share of the long edge)
SKY_COLOUR = 42.0                # RGB distance from the sky close by that still counts as sky
MIXED = (14.0, 95.0)             # the same for a pixel on the outline: all sky .. all leaf or bar
SOFT_EDGE = 7                    # px at 1800: leaves seen through glass are this blurred
DUST = 0.025                     # share of the long edge: a smaller mark inside the sky is dust on the glass
OUTLINE = 9.0                    # the sky ends at gradients above this (as aeroswap.FRINGE_EDGE) ...
FAINT_OUTLINE = 4.0              # ... or this, where the dark frame shows no sky: a pale curtain on a pale sky
SAME_COLOUR = 0.12               # how far a pixel's colour shares may be from the sky's and still be sky
WARM = 1.0                       # red over blue in the dark frame above this: a wall in the sun, not sky
SOFT = 2.0                       # px: noise of the dark frame is averaged over about this much
MIN_MATCHES = 25

NO_DARK = "This needs a RAW bracket with a dark exposure"
NO_MATCH = "The dark exposure could not be lined up with this photo"
NO_WINDOW = "No window with daylight found"
NO_SKY = "No sky visible through the window"


def darkest_exposure(bracket):
    """The bracket's darkest RAW as linear light (RGB, 0-1), or None if it has no such file."""
    frames = [f for f in one_lens(bracket)[0] if brightness(f) and file_type(f["path"]) in RAW_EXTS]
    if len(frames) < 2 and not (frames and is_pair(bracket)):
        return None
    with rawpy.imread(str(min(frames, key=brightness)["path"])) as raw:
        image = raw.postprocess(no_auto_bright=True, use_camera_wb=True, output_bps=16, gamma=(1, 1))
    return image.astype(np.float32) / 65535


def line_up(rgb, dark):
    """`dark` (RGB, linear light 0-1) warped onto the photo, or None if they can't be matched safely."""
    scale = min(1.0, WORK_EDGE / max(rgb.shape[:2]))
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    shrink = min(1.0, WORK_EDGE / max(dark.shape[:2]))
    lit = cv2.resize(dark, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    lit = sky_blend.to_srgb(lit / max(float(np.percentile(lit, 99.5)), 1e-4))
    even = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    sift = cv2.SIFT_create(nfeatures=6000)
    (ka, da), (kb, db) = (sift.detectAndCompute(even.apply(cv2.cvtColor(i, cv2.COLOR_RGB2GRAY)), None)
                          for i in (lit, small))
    if da is None or db is None or len(da) < MIN_MATCHES or len(db) < 2:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < MIN_MATCHES:
        return None
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    cv2.setRNGSeed(0)                                        # the same photo always gives the same preview
    warp, agree = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
    if warp is None or agree.sum() < max(MIN_MATCHES, 0.3 * len(good)):
        return None
    height, width = lit.shape[:2]
    corners = cv2.perspectiveTransform(np.float32([[0, 0], [width, 0], [width, height], [0, height]])[:, None], warp)
    if not cv2.isContourConvex(corners) or not 0.4 < cv2.contourArea(corners) / (small.shape[0] * small.shape[1]) < 4:
        return None
    full = np.diag([1 / scale, 1 / scale, 1]) @ warp @ np.diag([shrink, shrink, 1])
    return cv2.warpPerspective(dark, full, rgb.shape[1::-1], flags=cv2.INTER_LINEAR)


def find_glass(lined_up):
    """[(box, mask)] of the windows: where the darkest exposure is lit. `lined_up` as from line_up()."""
    light = lined_up.mean(axis=2)
    limit = max(LIT, OUTSHINES * float(np.median(light)))
    glass = light > limit
    unit = max(3, 2 * round(BARS * max(light.shape) / 2) + 1)
    small = cv2.resize(glass.astype(np.uint8), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    joined = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((max(3, unit // 4 | 1),) * 2, np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    labels = cv2.resize(labels.astype(np.float32), light.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(int)
    found = []
    for i in range(1, count):
        if stats[i][4] >= MIN_WINDOW * small.size:
            x, y, w, h = (int(v) * 4 for v in stats[i][:4])
            box = np.s_[y:min(y + h, light.shape[0]), x:min(x + w, light.shape[1])]
            found.append((box, (labels[box] == i) & glass[box]))
    return found


def sky_cover(rgb, lined_up, model=None):
    """How much of each pixel is sky behind glass, 0-1, or None if no window shows enough of it.

    AeroSwap finds the sky in each window. The dark frame then draws its outline: the sky is all glass of
    that colour as far down as AeroSwap saw it, and a pixel holds as much sky as it has of the sky's light.
    """
    cover = np.zeros(rgb.shape[:2], np.float32)
    for box, glass in find_glass(lined_up):
        seen = (aeroswap.sky_probability(np.ascontiguousarray(rgb[box]), model) > 0.5) & glass
        if seen.sum() < MIN_AGREED * MIN_SKY * cover.size:
            continue
        light = cv2.GaussianBlur(lined_up[box], (0, 0), SOFT)
        sky = np.median(light[seen], axis=0)
        if sky[0] > WARM * sky[2]:
            continue
        share = light / np.maximum(light.sum(axis=2, keepdims=True), 1e-6)
        alike = glass & (np.abs(share - sky / sky.sum()).sum(axis=2) < SAME_COLOUR)
        alike &= light.mean(axis=2) > DIM_PANE * sky.mean()
        solid = cv2.morphologyEx(alike.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        _count, labels, stats, centres = cv2.connectedComponentsWithStats(solid, connectivity=8)
        bottom = np.percentile(np.flatnonzero(seen.any(axis=1)), 98)
        pane = (stats[:, 4] > MIN_WINDOW * cover.size / 4) & (centres[:, 1] < bottom)
        pane[0] = False
        region = pane[labels].astype(np.uint8)
        if seen[region > 0].sum() < MIN_AGREED * region.sum():
            continue
        cover[box] = np.maximum(cover[box], region)
    if (cover > 0.5).mean() < MIN_SKY:
        return None
    return outline(rgb, cover)


def outline(rgb, found):
    """The sky's exact shape in the photo. `found` (0 or 1) comes from the dark frame, where bars and
    curtains stand a little elsewhere: only its middle is trusted, and from there the sky may spread to the
    first edge or other colour, never further than the camera can have moved."""
    long_edge = max(found.shape)
    reach = 2 * round(SHIFT * long_edge) + 1
    square = np.ones((reach, reach), np.uint8)
    solid = found.astype(np.uint8)
    core, allowed = cv2.erode(solid, square), cv2.dilate(solid, square) > 0
    size = max(6.0, 0.008 * long_edge)
    near_sky = sky_blend._spread(rgb.astype(np.float32), core.astype(np.float32), (size, 3 * size, 9 * size))
    distance = np.linalg.norm(rgb - near_sky, axis=2)
    # Dust on the glass has edges too: inside the middle only the colour counts.
    edges = aeroswap.edge_strength(rgb) > np.where(solid > 0, OUTLINE, FAINT_OUTLINE)
    open_sky = allowed & (distance < SKY_COLOUR) & ((core > 0) | ~edges)
    _count, labels = cv2.connectedComponents(open_sky.astype(np.uint8), connectivity=4)
    joined = np.zeros(labels.max() + 1, bool)
    joined[np.unique(labels[core > 0])] = True
    joined[0] = False
    sky = joined[labels].astype(np.uint8)
    unit = max(1.0, long_edge / aeroswap.EDGE_SCALE)
    small = np.ones((2 * round(1.5 * unit) + 1,) * 2, np.uint8)
    _count, labels, stats, _ = cv2.connectedComponentsWithStats(1 - sky, connectivity=8)
    dust = np.maximum(stats[:, 2], stats[:, 3]) < DUST * long_edge
    dust[0] = False
    dust[np.unique(labels[core == 0])] = False            # near a bar it may be part of the window
    dust = cv2.dilate(dust[labels].astype(np.uint8), small) > 0
    beside = cv2.dilate(sky, np.ones((2 * round(SOFT_EDGE * unit) + 1,) * 2, np.uint8)) > 0
    beside &= edges | (sky > 0)             # only where the photo itself is blurred: a pale curtain begins at once
    cover = (1 - sky_blend.ramp(distance, MIXED)) * (beside & allowed)
    cover[dust | (cv2.erode(sky, small) > 0)] = 1
    return cover.astype(np.float32)


def replace_window_sky(rgb, dark, sky_path=sky_presets.DEFAULT, model=None):
    """The photo with the sky in its windows replaced, or the reason why not. Nothing is written.

    rgb: the finished photo, uint8. dark: its darkest exposure, linear light 0-1, RGB, any size, or None.
    """
    def kept(reason):
        return aeroswap.SkyResult(None, False, reason, None)

    if dark is None:
        return kept(NO_DARK)
    lined_up = line_up(rgb, dark)
    if lined_up is None:
        return kept(NO_MATCH)
    if not find_glass(lined_up):
        return kept(NO_WINDOW)
    cover = sky_cover(rgb, lined_up, model)
    if cover is None:
        return kept(NO_SKY)
    horizon = aeroswap.horizon_row(cover)
    sky = aeroswap._read_rgb(sky_path) if sky_path not in sky_presets.PRESETS else sky_presets.load(sky_path)
    sky = sky_blend.match_photo(sky_presets.fit(sky, cover), rgb, cover, horizon)
    rows, columns = np.flatnonzero(cover.any(axis=1)), np.flatnonzero(cover.any(axis=0))
    box = np.s_[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
    light, new, c = sky_blend.to_linear(rgb[box]), sky_blend.to_linear(sky[box]), cover[box][:, :, None]
    size = max(8.0, 0.02 * max(cover.shape))
    old = sky_blend._spread(light, (cover[box] > 0.98).astype(np.float32), (size, 4 * size))
    # As in sky_blend: take the old sky's light out of each pixel and put the new sky's in.
    mixed = np.minimum(c * new + np.maximum(light - c * old, 0) * (1 - c), np.maximum(light, new))
    image = rgb.copy()
    np.copyto(image[box], sky_blend.to_srgb(mixed), where=c > 0)
    return aeroswap.SkyResult(image, True, None, float((cover > 0.5).mean()), cover)
