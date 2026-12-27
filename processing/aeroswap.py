"""AeroSwap: replace the sky in a fused exterior photo with a clear blue sky.

    replace_sky(rgb, exterior) -> SkyResult
    scene_verdict(bgr)         -> True / False / None from SceneSense

Only photos that really contain sky are changed. `exterior` is SceneSense's verdict:
only True (confident exterior) goes on to the sky checks, which decide whether real sky
is present. False (interior) and None (unsure) are skipped: a missed sky is a small
problem, a sky on somebody's ceiling is not.

Steps, one function each so every step can be tested and tuned on its own:
  1. sky_probability  the model's per-pixel sky probability, scaled to full size
  2. check_safe       skip instead of guessing: not an exterior, little sky, unsure mask, night
  3. fill_frame_edge  undo the model's fade along the outer edge of the photo
     refine_alpha     near uncertain edges, drop pixels whose colour is far from the
                      nearby sky (branches, roof edges), but make clouds the model
                      already called sky fully opaque
  4. blue_sky         clear-sky gradient, deep blue at the top, pale at the skyline
  5. match_lighting   small colour shift of the house toward the new sky
  6. sky_blend        exchange the old sky's light for the new sky's, pixel by pixel

A night or dusk photo keeps its real sky; only a blue-hour sky can be chosen for it, by hand.
Night look (`night`, by hand only): a daytime photo is darkened and turned bluer before a night sky goes
in, after the sky was found on the photo as it is.
A photo the model is unsure about because of trees is tried, and kept only if the result
has no pale rims and the house is untouched.

The input image is never modified. Only save_sky_version() writes to disk, and
it always writes a NEW file, refusing to overwrite the fused photo or the sky photo.

The model is chosen by checkpoint path: a TorchScript file (.ts, v1) or a
training checkpoint / state_dict (.pt, v2). The default is v2.

Every threshold below is an untuned first guess, to be tuned on labelled
property photos.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from processing import sky_blend, sky_presets
from core.image_io import extra_path, remove_extra, imread_any, imwrite_any, write_image, writing

CHECKPOINTS = Path(__file__).resolve().parents[1] / "models" / "checkpoints"
V1_CHECKPOINT = CHECKPOINTS / "aeroswap_skyfinder_v1.ts"   # SkyFinder only (TorchScript)
V2_CHECKPOINT = CHECKPOINTS / "aeroswap_ade_v2.pt"         # v1 fine-tuned on ADE20K (plain weights)
# v2 is the default: on 404 ADE20K validation images its sky IoU is 0.927 vs v1's 0.627.
# See models/checkpoints/README.md.
DEFAULT_CHECKPOINT = V2_CHECKPOINT

# Safety checks (fractions of the image unless stated).
MIN_SKY_FRACTION = 0.03        # less sky than this is not worth replacing
MAX_SKY_FRACTION = 0.90        # nearly all "sky" means a bad mask or a sky-only shot
TOP_BAND_FRACTION = 0.05       # height of the strip along the top edge that is checked
MIN_TOP_SKY = 0.30             # sky must cover at least this much of that strip
UNSURE_RANGE = (0.2, 0.8)      # probabilities in here count as "the model is unsure"
MAX_UNSURE_RATIO = 0.25        # unsure pixels, relative to the sky area
# Fine detail in the unsure area (median Laplacian on a 1024 px copy) that means foliage. On our
# 17 shoot photos: 24 and 42 where the sky is seen through trees, 5 or less everywhere else.
FOLIAGE_TEXTURE = 12.0
# There used to be a rule that sky must be brighter than the scene, to catch ceilings. SceneSense now
# does that, and the rule rejected real deep-blue skies: on the ADE20K training photos removing it
# replaced 17 more real skies of 373, for 1 more false one of 870.
# A daytime sky is bright in absolute terms too: median lightness (LAB L, 0-100) of the
# masked sky. Below this the photo is a night or dusk shot, and a bright blue daytime sky
# would be wrong (seen on a near-black synthetic bracket: 6.6/100 photo given a blue sky).
# First guess between dusk (~20-45) and overcast daylight (the one real replaced sky: 60).
MIN_SKY_LIGHTNESS = 40.0
# A sky already in sunset colours (median LAB a*, b*): the sunset photo measured 18 and 9, the day skies
# a* of 2 or less. Its light would not fit a day sky.
SUNSET_SKY = (10.0, 4.0)
# Nearly everything black: the brightest parts of the house (95th percentile, LAB L) are darker than this.
# The nearly black test photo measured 12; night photos with a lit house 36 or more.
MIN_HOUSE_LIGHTNESS = 20.0
TOO_DARK = "Too dark to replace the sky cleanly"

NIGHT = "night or dusk photo"      # in the reason of both rules; the interface looks for it

# A grey sky (median LAB chroma: 3 on the overcast photos, 8-16 under open skies) means soft, flat light.
FLAT_CHROMA = 6.0
ALREADY_NIGHT = "Night look was not used: this is already a night or dusk photo"
LIGHT_WARNING = "This sky may not match the light in this photo"

# Trial for a photo with an unsure mask around trees (see sky_blend.halo_share and spill_share).
MAX_HALO = 0.04
MAX_SPILL = 0.002

# Edge refinement.
CONFIDENT_SKY = 0.95               # pixels above this define the local sky colour
REFINE_BAND = (0.02, 0.98)         # only pixels the model is unsure about are refined
SKY_COLOUR_TOLERANCE = 60.0        # RGB distance from the local sky colour at which alpha reaches 0
LOCAL_SKY_FRACTION = 0.03          # neighbourhood for the local sky colour, fraction of the long edge
FRAME_EDGE = 7 / 512               # the model's output fades over about this much of each side
FRAME_COLOUR_TOLERANCE = 40.0      # RGB distance from the pixel just inside at which the fill stops

# Clouds that refine_alpha must not thin out. Gradients are colour levels per pixel, measured after
# scaling to EDGE_SCALE pixels on the long side so they mean the same at every photo size.
EDGE_SCALE = 1800
OBJECT_EDGE = 40.0                 # an outline sharper than this is a thing (wire, pole), not a cloud
OBJECT_OUTLINE = 13.5              # nor is a small one with an edge this strong nearly all the way round: a
OBJECT_SIZE = (0.006, 0.05)        # pale bird measured 15, small clouds 12 or less. Fractions of the long edge
OBJECT_CALM = 3.0                  # upper-quartile gradient of the sky around it: 1 around that bird, while
                                   # scraps of cloud among other clouds have 5 or more
OBJECT_SOLID = 0.25                # share of its box it fills: less is a stray line, not a bird
CLOUD_MAX_TEXTURE = 14.0           # median gradient inside a cloud; leaves and needles are far busier
CLOUD_MIN_ENCLOSED = 0.97          # share of its outline that must be sky; a wall also meets the building
# Old sky left beside a roofline, where the model's mask fades out too early.
FRINGE_REACH = 0.03                # twice how far from the mask it may be filled, fraction of the long edge
FRINGE_COLOUR = 55.0               # RGB distance from the nearby sky that still counts as sky
FRINGE_EDGE = 9.0                  # filling stops at gradients above this
FRINGE_SMOOTH = 4.0                # Where the model says "not sky", also stop where more than FRINGE_ROUGH of
FRINGE_ROUGH = 0.45                # the neighbourhood is above this: a hazy hill (half of it is; sky under a tenth)

# Replacement sky and lighting.
SKY_TOP_RGB = (70, 130, 200)       # deep blue at the top of the frame
SKY_HORIZON_RGB = (185, 215, 240)  # pale blue at the skyline
LIGHTING_STRENGTH = 0.40           # fraction of the sky's colour change applied to the house
NIGHT_GAMMA = 2.2
NIGHT_LIGHT = (0.10, 0.12, 0.20)   # Night look at 100%: share of the R, G and B light that is left
STRIP_ROWS = 512                   # composite in strips to keep float copies small

_models = {}


@dataclass
class SkyResult:
    image: np.ndarray | None      # RGB uint8 result, None when skipped
    applied: bool
    reason: str | None            # why it was skipped, None when applied
    sky_fraction: float | None    # share of pixels the model called sky (> 0.5)
    alpha: np.ndarray | None = None  # 0-1 share of each pixel that was exchanged
    warning: str | None = None    # shown with the result, never blocks it
    night: float = 0.0            # how far Night look darkened the photo, 0-1


def _check_rgb(rgb):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("expected an RGB uint8 image")


# ---------------------------------------------------------------- 1. model

def load_model(checkpoint=DEFAULT_CHECKPOINT):
    """Load once and cache. .pt: a training checkpoint ({"model": state_dict}) or a bare state_dict."""
    import torch

    path = Path(checkpoint)
    key = str(path.resolve())
    if key not in _models:
        if path.suffix == ".pt":
            from models.aeroswap import AeroSwapNet
            state = torch.load(path, map_location="cpu", weights_only=True)
            model = AeroSwapNet(pretrained=False)
            model.load_state_dict(state.get("model", state))
        else:
            model = torch.jit.load(str(path), map_location="cpu")
        _models[key] = model.eval()
    return _models[key]


def sky_probability(rgb, model=None):
    """Float32 map, same size as `rgb`, 0..1 = how likely each pixel is sky."""
    from models.infer_sky import infer  # same preprocessing as training: RGB/255 at 512x512

    _check_rgb(rgb)
    if model is None:
        model = load_model()
    small = infer(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), model, "cpu")
    height, width = rgb.shape[:2]
    return cv2.resize(small.astype(np.float32) / 255.0, (width, height), interpolation=cv2.INTER_LINEAR)


# ---------------------------------------------------------------- 2. safety

def scene_verdict(bgr):
    """SceneSense's answer about a photo, as verdict_of() puts it."""
    from processing.scenesense import is_exterior

    return verdict_of(*is_exterior(bgr, db_path=None))


def verdict_of(exterior, confidence):
    """is_exterior()'s answer as True (exterior), False (confident interior) or None (unsure).

    SceneSense reports unsure as (False, 0.2); a confidence >= 0.5 is a clear decision.
    """
    if exterior:
        return True
    return False if confidence >= 0.5 else None


def _is_foliage(rgb, area):
    """True if `area` is full of fine detail, as sky seen through branches is."""
    scale = min(1.0, 1024 / max(area.shape))
    size = (max(1, round(area.shape[1] * scale)), max(1, round(area.shape[0] * scale)))
    grey = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), size, interpolation=cv2.INTER_AREA)
    small = cv2.resize(area.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    return bool(small.any()) and float(np.median(np.abs(cv2.Laplacian(grey, cv2.CV_32F))[small])) > FOLIAGE_TEXTURE


def check_safe(prob, exterior, rgb=None):
    """Return a reason to skip, or None if real sky is present and can be replaced.

    exterior: True -> the sky checks decide; False (interior) or None (unsure) -> skip.
    With `rgb`, also require the masked sky to be bright enough for daytime.
    """
    if exterior is False:
        return "SceneSense is confident this is an interior"
    if exterior is None:
        return "SceneSense is not sure this is outdoors"
    sky = prob > 0.5
    fraction = float(sky.mean())
    if fraction < MIN_SKY_FRACTION:
        return f"too little sky ({fraction:.1%})"
    if fraction > MAX_SKY_FRACTION:
        return f"almost all sky ({fraction:.1%}); the mask or framing looks wrong"
    band = max(1, round(prob.shape[0] * TOP_BAND_FRACTION))
    top = float(sky[:band].mean())
    if top < MIN_TOP_SKY:
        return f"sky does not reach the top edge ({top:.0%} of the top strip)"
    lo, hi = UNSURE_RANGE
    unsure = float(((prob > lo) & (prob < hi)).sum()) / max(int(sky.sum()), 1)
    if unsure > MAX_UNSURE_RATIO:
        where = " around trees" if rgb is not None and _is_foliage(rgb, (prob > lo) & (prob < hi)) else ""
        return f"mask is unsure{where} ({unsure:.0%} of the sky area)"
    if rgb is not None:
        return night_reason(rgb, sky)
    return None


def _sky_lab(rgb, sky):
    """L*, a*, b* of the pixels in `sky`; a sample is enough for a median."""
    pixels = rgb[sky]
    pixels = pixels[::max(1, len(pixels) // 200_000)]
    return cv2.cvtColor(pixels[None].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[0]


def night_reason(rgb, sky):
    """Why a day sky would be wrong here: a dark sky, or one already in sunset colours. None if neither."""
    lightness, a, b = np.median(_sky_lab(rgb, sky), axis=0)
    if lightness < MIN_SKY_LIGHTNESS and not sky.all():
        house = _sky_lab(rgb, ~sky)[:, 0]
        if np.percentile(house, 95) < MIN_HOUSE_LIGHTNESS:
            return TOO_DARK                       # the house can't be told from the sky: offer nothing
    if lightness < MIN_SKY_LIGHTNESS:
        return f"sky too dark for a daytime sky ({lightness:.0f}/100); {NIGHT}"
    if a > SUNSET_SKY[0] and b > SUNSET_SKY[1]:
        return f"sky already in sunset colours; {NIGHT}"
    return None


def is_night(reason):
    return NIGHT in (reason or "")


def light_warning(rgb, prob, sky_path):
    """LIGHT_WARNING if a strong sun or sunset sky is put on a photo with a grey sky, else None."""
    lab = _sky_lab(rgb, prob > 0.5)
    flat = float(np.median(np.hypot(lab[:, 1], lab[:, 2]))) < FLAT_CHROMA
    return LIGHT_WARNING if flat and sky_presets.strong_light(sky_path) else None


# ---------------------------------------------------------------- 3. edges

def fill_frame_edge(rgb, prob):
    """Undo the model's fade along the photo's outer edge, which left a line of old sky there.

    Each strip takes the probability found just inside it, but only where that is
    confident sky and the pixel has the same colour, so a wall or branch at the
    edge of the frame is not filled. Never lowers a probability.
    """
    out = prob.astype(np.float32).copy()
    height, width = out.shape
    # Views, not copies: writing to a view (transposed or flipped) writes to `out`.
    for alpha, img, size in ((out, rgb, height), (out[::-1], rgb[::-1], height),
                             (out.T, rgb.transpose(1, 0, 2), width),
                             (out.T[::-1], rgb.transpose(1, 0, 2)[::-1], width)):
        depth = max(1, round(size * FRAME_EDGE))
        if depth >= size:
            continue
        inner = alpha[depth]
        distance = np.linalg.norm(img[:depth].astype(np.float32) - img[depth].astype(np.float32), axis=2)
        fill = (inner > CONFIDENT_SKY) & (distance < FRAME_COLOUR_TOLERANCE)
        alpha[:depth] = np.where(fill, np.maximum(alpha[:depth], inner), alpha[:depth])
    return out


def edge_strength(rgb):
    """Gradient per pixel at EDGE_SCALE size, the strongest of the three colour channels."""
    sigma = max(rgb.shape[:2]) / EDGE_SCALE
    soft = cv2.GaussianBlur(rgb, (0, 0), sigma) if sigma > 1 else rgb
    slopes = [cv2.Sobel(soft, cv2.CV_16S, *axis) for axis in ((1, 0), (0, 1))]
    out = np.empty(rgb.shape[:2], np.float32)

    def measure(y, end):
        gx, gy = (sky_blend.high(np.abs(slope[y:end])).astype(np.float32) for slope in slopes)
        out[y:end] = cv2.magnitude(gx, gy) / 8 * max(sigma, 1.0)

    sky_blend.each(measure, sky_blend.strips(len(rgb)))
    return out


def _enclosed(area, sky):
    """Yield (box, region, rim) for each connected piece of `area` whose surroundings are sky."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((area & sky).astype(np.uint8), connectivity=8)
    kernel = np.ones((3, 3), np.uint8)
    for i in range(1, count):
        x, y, w, h, _area = stats[i]
        box = (slice(max(0, y - 2), y + h + 2), slice(max(0, x - 2), x + w + 2))
        region = labels[box] == i
        grown = cv2.dilate(region.astype(np.uint8), kernel).astype(bool)
        outline = grown & ~region
        if not outline.any() or sky[box][outline].mean() >= CLOUD_MIN_ENCLOSED:
            yield box, region, grown & ~cv2.erode(region.astype(np.uint8), kernel).astype(bool)


def _sky_to_the_frame(prob):
    """Where the model says sky. Its output fades at the frame, so there the row just inside decides."""
    m = max(1, round(FRAME_EDGE * max(prob.shape)))
    sky = prob > 0.5
    if min(prob.shape) > 4 * m:
        sky |= np.pad(sky[m:-m, m:-m], m, mode="edge")
    return sky


def object_area(prob, alpha, edges):
    """Small things in the sky, such as a bird: unlike the sky, with an edge nearly all the way round.

    A faint one only counts in calm sky: among clouds it can't be told from a scrap of cloud.
    """
    found = np.zeros(prob.shape, np.uint8)
    reach = max(3, 2 * round(2 * max(prob.shape) / EDGE_SCALE) + 1)
    kernel = np.ones((reach, reach), np.uint8)
    beside = cv2.dilate(edges, kernel)                      # strongest edge close to each pixel
    unit = max(prob.shape) / EDGE_SCALE

    def calm_around(box, region):
        margin = round(20 * unit)
        wide = tuple(slice(max(0, s.start - margin), s.stop + margin) for s in box)
        inside = np.zeros(edges[wide].shape, np.uint8)
        top, left = (s.start - w.start for s, w in zip(box, wide))
        inside[top:top + region.shape[0], left:left + region.shape[1]] = region
        away = cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5)
        ring = edges[wide][(away > 6 * unit) & (away < 18 * unit)]
        return ring.size > 0 and np.percentile(ring, 75) < OBJECT_CALM

    for box, region, rim in _enclosed(alpha < 0.5, _sky_to_the_frame(prob)):
        small, large = (f * max(prob.shape) for f in OBJECT_SIZE)
        if not small <= max(region.shape) - 4 <= large or region.mean() < OBJECT_SOLID:
            continue
        outline = np.percentile(beside[box][rim], 10)
        if outline >= OBJECT_EDGE or (outline >= OBJECT_OUTLINE and calm_around(box, region)):
            found[box] |= region
    return cv2.dilate(found, kernel).astype(bool)           # with its soft outline


def cloud_area(prob, thinned, edges):
    """Which of the `thinned` pixels are cloud: smooth, soft-edged and enclosed by sky, in any colour.

    `thinned` marks what refine_alpha made more transparent because its colour is unlike the
    sky around it. That is right for a branch, which has a sharp outline, and for a
    wall or roof, which meets the building somewhere. A cloud has neither. Only pixels
    the model itself calls sky (> 0.5) are considered.
    """
    found = np.zeros(prob.shape, bool)
    for box, region, rim in _enclosed(thinned, _sky_to_the_frame(prob)):
        if np.percentile(edges[box][rim], 75) < OBJECT_EDGE and np.median(edges[box][region]) < CLOUD_MAX_TEXTURE:
            found[box] |= region
    return found


def fringe_area(prob, alpha, distance, edges):
    """Old sky beside a roofline that the model's soft mask edge left half-visible.

    Filled from sure sky (`alpha`: the mask after the colour check) outwards, a short way only and never across an edge: through
    pixels of the nearby sky's colour (`distance`), or of any colour where the model itself
    says sky (a sunset cloud that touches the building).
    """
    sure = alpha > CONFIDENT_SKY
    reach = max(3, int(FRINGE_REACH * max(prob.shape)) | 1)
    near = cv2.dilate((prob > 0.5).astype(np.uint8), np.ones((reach, reach), np.uint8)).astype(bool)
    alike = (distance < FRINGE_COLOUR) & near
    barrier = cv2.dilate((edges > FRINGE_EDGE).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    doubtful = alike & ~barrier & (prob <= 0.5)
    window = (max(3, 2 * round(8 * max(prob.shape) / EDGE_SCALE) + 1),) * 2
    textured = cv2.blur((doubtful & (edges > FRINGE_SMOOTH)).astype(np.float32), window)
    barrier |= doubtful & (textured > FRINGE_ROUGH * cv2.blur(doubtful.astype(np.float32), window))
    open_sky = sure | ((alike | (prob > 0.5)) & ~barrier)
    _count, labels = cv2.connectedComponents(open_sky.astype(np.uint8), connectivity=4)
    reached = np.zeros(labels.max() + 1, bool)
    reached[np.unique(labels[sure])] = True
    reached[0] = False
    area = reached[labels]
    # The barrier is wider than the edge itself: take back the pixels on the sky's side of it.
    # Only those of the sky's own colour, so the step cannot land on a wall.
    return area | (cv2.dilate(area.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & alike)


def _wide_sky(rgb, confident, k):
    """Mean colour of the sure sky within k/2 pixels, worked out on a small copy; far away where there is none."""
    height, width = confident.shape
    scale = min(1.0, 1024 / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    sure = cv2.resize(confident, size, interpolation=cv2.INTER_AREA)
    sure[sure < 1] = 0
    img = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    k = max(3, int(k * scale) | 1)
    weight = cv2.blur(sure, (k, k))
    sky = cv2.blur(img * sure[:, :, None], (k, k)) / np.maximum(weight, 1e-6)[:, :, None]
    sky[weight <= 1e-3] = 1e4
    return cv2.resize(sky, (width, height), interpolation=cv2.INTER_LINEAR)


def refine_alpha(rgb, prob, strength=None):
    """Lower alpha where a pixel near an uncertain edge doesn't look like the nearby sky.

    The model sees a 512 px copy, so a thin branch or a roof edge becomes a blurry
    in-between value once scaled up. Here the local sky colour is estimated from
    confidently-sky pixels around each point; inside the uncertain band, a pixel's
    alpha is capped by how similar its colour is to that sky.

    Two exceptions make alpha 1 instead, so no old sky shows through: clouds, whose colour
    also differs from the sky (see cloud_area), and the strip of old sky beside a
    roofline (see fringe_area). Neither crosses an edge, so a wall cannot become sky.

    A guided filter was tried first and measured: it did not improve upscaled
    masks (it needs the mask to already hint at the detail; a 2 px branch leaves
    no trace in a 512 px mask).
    """
    prob = prob.astype(np.float32)
    confident = (prob > CONFIDENT_SKY).astype(np.float32)
    k = max(3, int(LOCAL_SKY_FRACTION * max(prob.shape)) | 1)
    weight = cv2.blur(confident, (k, k))
    far = weight <= 1e-3                            # no sure sky close by: compare with a wider area
    wide = _wide_sky(rgb, confident, 3 * k) if confident.any() and far.any() else None
    total = np.empty(rgb.shape, np.float32)
    distance = np.empty(prob.shape, np.float32)

    def weigh(y, end):
        total[y:end] = rgb[y:end] * confident[y:end, :, None]

    def compare(y, end):
        local_sky = total[y:end] / np.maximum(weight[y:end], 1e-6)[:, :, None]
        if wide is not None:
            np.copyto(local_sky, wide[y:end], where=far[y:end, :, None])
        away = rgb[y:end] - local_sky
        distance[y:end] = np.sqrt((away[:, :, 0] ** 2 + away[:, :, 1] ** 2) + away[:, :, 2] ** 2)

    sky_blend.each(weigh, sky_blend.strips(len(rgb)))
    total = cv2.blur(total, (k, k))
    sky_blend.each(compare, sky_blend.strips(len(rgb)))
    del total, wide
    similarity = np.clip(1.0 - distance / SKY_COLOUR_TOLERANCE, 0.0, 1.0)
    lo, hi = REFINE_BAND
    band = ((prob > lo) & (prob < hi)).astype(np.uint8)
    zone = cv2.dilate(band, np.ones((5, 5), np.uint8)).astype(bool) & (weight > 1e-3)
    alpha = prob.copy()
    alpha[zone] = np.minimum(prob[zone], similarity[zone])
    if confident.any():
        edges = edge_strength(rgb) if strength is None else strength
        objects = object_area(prob, alpha, edges)
        thinned = (alpha < CONFIDENT_SKY) & ~objects
        filled = (fringe_area(prob, alpha, distance, edges) & ~objects) | cloud_area(prob, thinned, edges)
        # The fill stops at a cloud's own edges: judge the thin outlines it left behind as well.
        filled |= cloud_area(prob, thinned & ~filled, edges)
        alpha[filled] = 1.0
    return alpha


# ---------------------------------------------------------------- 4. new sky

def horizon_row(alpha):
    """Lowest row that is still sky (98th percentile, so a few stray pixels don't count)."""
    rows = np.nonzero(alpha > 0.5)[0]
    if rows.size == 0:
        return alpha.shape[0] // 2
    return int(np.percentile(rows, 98))


def blue_sky(height, width, skyline_row):
    """Clear-sky gradient (RGB uint8): deep blue at the top, pale from the skyline down."""
    top = np.array(SKY_TOP_RGB, np.float32)
    horizon = np.array(SKY_HORIZON_RGB, np.float32)
    t = np.clip(np.arange(height, dtype=np.float32) / max(skyline_row, 1), 0.0, 1.0)[:, None]
    column = np.rint(top * (1.0 - t) + horizon * t).astype(np.uint8)
    return np.repeat(column[:, None, :], width, axis=1)


# ---------------------------------------------------------------- 5. lighting

def lighting_shift(rgb, alpha, sky_rgb, strength, kind=None):
    """CIELAB delta in natural units. Limit the full-strength shift before scaling it."""
    mask = (alpha > .9).astype(np.uint8)
    if not mask.any():
        return np.zeros(3, np.float32)

    def mean(image):
        # OpenCV packs L* into 0..255 and offsets a/b by 128. Offsets cancel in the delta.
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        return np.array(cv2.mean(lab, mask=mask)[:3], np.float32)

    delta = mean(sky_rgb) - mean(rgb)
    delta[0] /= 2.55
    if kind in ("sunset", "blue-hour"):
        delta[0] = min(-4, delta[0] - 4)
        delta[1] = max(2, delta[1] + 2)
        delta[2] = max(4, delta[2] + 4)
    limits = np.array([10, 8, 8], np.float32)
    return np.clip(delta, -limits, limits) * float(np.clip(strength, 0, 1))


def match_lighting(rgb, alpha, sky_rgb, strength=LIGHTING_STRENGTH, kind=None):
    """Feather a capped lighting correction into the foreground, in strips."""
    if strength == 0:
        return rgb.copy()
    delta = lighting_shift(rgb, alpha, sky_rgb, strength, kind)
    if not delta.any():
        return rgb.copy()
    softened = cv2.GaussianBlur(alpha, (0, 0), max(1., min(alpha.shape) / 350))
    out = rgb.copy()

    def relight(y, end):
        section = slice(y, end)
        weight = 1 - np.maximum(alpha[section], softened[section])
        if not weight.any():
            return
        lab = cv2.cvtColor(rgb[section].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        lab += weight[:, :, None] * delta
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        out[section] = np.clip(np.rint(result * 255), 0, 255).astype(np.uint8)
        np.copyto(out[section], rgb[section], where=(weight == 0)[:, :, None])

    sky_blend.each(relight, sky_blend.strips(len(rgb)))
    return out


def night_factors(night):
    """What Night look multiplies the R, G and B values by, for `night` from 0 (no change) to 1.

    ((v ** 2.2) * light) ** (1 / 2.2) is v * light ** (1 / 2.2). In between, the exponent grows evenly, so
    every step of the slider darkens by the same ratio.
    """
    return np.float32(NIGHT_LIGHT) ** (float(np.clip(night, 0, 1)) / NIGHT_GAMMA)


def darken(rgb, night):
    """The photo as if taken at night: linear = (rgb/255)^2.2, less light in each colour, then ^(1/2.2)."""
    values = np.arange(256, dtype=np.float32)
    return cv2.merge([cv2.LUT(channel, np.rint(values * factor).astype(np.uint8))
                      for channel, factor in zip(cv2.split(rgb), night_factors(night))])


# ---------------------------------------------------------------- 6. blend

def composite(rgb, sky_rgb, alpha):
    """photo * (1 - alpha) + sky * alpha, in strips of rows. alpha 0 keeps the photo exactly."""
    if sky_rgb.shape != rgb.shape or alpha.shape != rgb.shape[:2]:
        raise ValueError("photo, sky and alpha must be the same size")
    out = np.empty_like(rgb)
    for y in range(0, rgb.shape[0], STRIP_ROWS):
        a = alpha[y:y + STRIP_ROWS, :, None].astype(np.float32)
        blend = rgb[y:y + STRIP_ROWS] * (1.0 - a) + sky_rgb[y:y + STRIP_ROWS] * a
        out[y:y + STRIP_ROWS] = np.rint(blend).astype(np.uint8)
    return out


def overlay_mask(rgb, prob, colour=(255, 0, 255)):
    """Review image: pixels the model calls sky (> 0.5) tinted, for showing what was detected."""
    out = rgb.copy()
    sky = prob > 0.5
    out[sky] = (0.5 * rgb[sky] + 0.5 * np.array(colour)).astype(np.uint8)
    return out


# ---------------------------------------------------------------- entry point

def replace_sky(rgb, exterior, sky_rgb=None, prob=None, model=None, strength=LIGHTING_STRENGTH, sky_path=None,
                chosen=False, night=0.0):
    """Replace the sky, or explain why not.

    rgb:      fused photo, RGB uint8. Never modified.
    exterior: SceneSense's verdict (see scene_verdict): True -> the sky checks
              decide; False (interior) or None (unsure) skips before running the model.
    sky_rgb:  replacement sky photo (cropped to fit); None generates a clear blue sky.
    prob:     precomputed sky_probability() map, to reuse one model run.
    chosen:   the user picked this sky for this photo. Only then may a night or dusk photo
              get a new sky, and only a blue-hour one.
    night:    Night look, 0-1: darken a daytime photo this far. A night or dusk photo is left as bright as it is.
    """
    _check_rgb(rgb)
    if exterior is not True:
        return SkyResult(None, False, check_safe(None, exterior), None)
    if prob is None:
        prob = sky_probability(rgb, model)
    if prob.shape != rgb.shape[:2]:
        raise ValueError("probability map must match the image size")
    fraction = float((prob > 0.5).mean())
    path = Path(sky_path) if sky_path else None
    reason = check_safe(prob, exterior, rgb)
    wanted, photo = night, rgb
    trees = reason if (reason or "").startswith("mask is unsure around trees") else None
    if trees:
        reason = night_reason(rgb, prob > 0.5)
    already = is_night(reason)
    if already:
        night = 0.0
    if is_night(reason) and chosen and sky_rgb is None and path and sky_presets.type_of(path) == "blue-hour":
        reason = None
    if reason:
        return SkyResult(None, False, reason, fraction)

    # After check_safe, which judges the model's own mask: these steps never change which photos qualify.
    faint = sky_blend.FAINT_SKY if trees else sky_blend.CLEAR_FAINT
    joined = sky_blend.open_sky(prob, faint)          # without windows and other islands of "sky"
    strength_map = edge_strength(rgb)
    alpha = refine_alpha(rgb, fill_frame_edge(rgb, joined), strength_map)
    if not (alpha > .5).any():
        return SkyResult(None, False, "No visible sky after edge refinement", fraction)
    edges = sky_blend.Edges(rgb, joined, alpha, faint)
    cover = sky_blend.coverage(rgb, joined, alpha, edges, strength_map)
    if not (cover > .5).any():
        return SkyResult(None, False, "No visible sky after edge refinement", fraction)
    del alpha, strength_map
    if night:                               # the sky was found on the photo as it is; from here on it is dark
        rgb = darken(rgb, night)
        edges.darken(night_factors(night))
    height, width = rgb.shape[:2]
    horizon = horizon_row(cover)
    kind = sky_presets.kind(path)
    if kind:
        sky = sky_presets.fit(sky_presets.load(path), cover)
    elif sky_rgb is None and path is None:
        sky = blue_sky(height, width, horizon)
    else:
        from processing.sky_replace import fill_frame
        sky = fill_frame(_read_rgb(path) if path else sky_rgb, width, height)
    generated = sky_rgb is None and path is None      # already pale at the horizon
    evening = path is not None and sky_presets.type_of(path) in ("blue-hour", "sunset")
    lift = 0 if generated else sky_blend.HORIZON_LIFT * (0.3 if evening else 1)
    sky = sky_blend.match_photo(sky, rgb, cover, horizon, lift)
    base = match_lighting(rgb, cover, sky, strength, kind) if strength else rgb
    image = sky_blend.recolour(rgb, base, sky, cover, edges)
    if night:
        sky_blend.dim_rim(image, sky, cover, edges)
    if trees and (sky_blend.halo_share(image, sky, cover) > MAX_HALO
                  or sky_blend.spill_share(prob, cover, faint) > MAX_SPILL):
        return SkyResult(None, False, trees, fraction)
    warning = ALREADY_NIGHT if already and wanted else light_warning(photo, prob, path) if sky_rgb is None else None
    return SkyResult(image, True, None, fraction, cover, warning, night)


# ---------------------------------------------------------------- saving

def _read_rgb(path):
    bgr = imread_any(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_sky_version(fused_path, output_path, exterior, sky_path=None, prob=None, model=None, strength=LIGHTING_STRENGTH,
                     night=0.0):
    """Replace the sky at full resolution and write it to a NEW file. Returns the SkyResult.

    Refuses to overwrite the fused photo or the sky photo, and writes through a
    temporary file so a crash never leaves a half-written image. Raises ValueError
    if the sky checks decide not to replace: the preview may have passed on a
    smaller copy, but the full-resolution run is what gets saved.
    """
    fused_path, output_path = Path(fused_path), Path(output_path)
    protected = {fused_path.resolve()}
    if sky_path is not None:
        protected.add(Path(sky_path).resolve())
    if output_path.resolve() in protected:
        raise ValueError("sky version cannot overwrite an input photo")
    if output_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
        raise ValueError("sky version must be a JPEG or PNG")

    rgb = _read_rgb(fused_path)
    result = replace_sky(rgb, exterior, sky_path=sky_path, prob=prob, model=model, strength=strength,
                         chosen=True, night=night)
    if not result.applied:
        raise ValueError(f"sky not replaced: {result.reason}")
    write_version(result.image, output_path)
    return result


def write_version(rgb, output_path):
    """Write a sky version through a temporary file, so a crash never leaves half an image."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.stem + ".tmp" + output_path.suffix)
    options = [cv2.IMWRITE_JPEG_QUALITY, 95] if output_path.suffix.lower() in (".jpg", ".jpeg") else []
    try:
        if not imwrite_any(temporary, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), options):
            raise OSError(f"could not write sky version: {temporary}")
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)


# ---------------------------------------------------------------- pipeline step

_ASK_SCENESENSE = object()

SHORT_REASONS = (                 # list labels for why a sky was not replaced
    ("interior", "interior"),
    ("too little sky", "no sky"),
    ("almost all sky", "mostly sky"),
    ("top edge", "sky not at top"),
    ("not sure", "scene unsure"),
    (NIGHT, "night or dusk"),
    (TOO_DARK, "too dark to replace cleanly"),
)


def short_reason(reason):
    """A few words for a skip reason, for a list row; the full reason stays in SkyResult."""
    if (reason or "").startswith("mask is unsure"):      # "mask unsure around trees (51%)"
        return reason.replace("mask is unsure", "mask unsure").replace(" of the sky area", "")
    for key, label in SHORT_REASONS:
        if key in (reason or ""):
            return label
    return "skipped"


def nosky_path(out_path):
    """Where the untouched version is kept when the sky is replaced: name_nosky.jpg."""
    return extra_path(out_path, "_nosky")


def sky_step(rgb, out_path, exterior=_ASK_SCENESENSE, prob=None, model=None, quality=95,
             sky_path=sky_presets.DEFAULT, strength=LIGHTING_STRENGTH):
    """Last pipeline step, after `rgb` has been written to `out_path`: replace the sky if present.

    Replaced: the untouched file moves to nosky_path(out_path) and out_path gets the
    sky version, so nothing is lost and a bad replacement is easy to undo.
    Skipped: out_path is left as written, and a stale _nosky file from an earlier run
    of the same bracket is deleted so it cannot be mistaken for this run's original.
    `exterior` is SceneSense's verdict on the merged image, before contrast and colour, so that a
    slider cannot change the decision. Without it, SceneSense is asked about `rgb`.
    Returns the SkyResult.
    """
    out_path = Path(out_path)
    nosky = nosky_path(out_path)
    if exterior is _ASK_SCENESENSE:
        exterior = scene_verdict(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    result = replace_sky(rgb, exterior, prob=prob, model=model, sky_path=sky_path, strength=strength)
    if not result.applied:
        with writing(nosky):
            remove_extra(nosky)
        return result
    temporary = out_path.with_name(out_path.stem + ".sky.tmp" + out_path.suffix)
    try:
        write_image(temporary, cv2.cvtColor(result.image, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, quality])
        with writing(out_path):
            nosky.parent.mkdir(exist_ok=True)
            os.replace(out_path, nosky)        # keep the untouched output
            os.replace(temporary, out_path)    # the main output now has the new sky
    finally:
        temporary.unlink(missing_ok=True)
    return result


def remove_stale_nosky(out_path):
    """When sky replacement is switched off, drop a _nosky file left by an earlier run."""
    remove_extra(nosky_path(out_path))
