"""Input quality gate: inspect photos before processing and say why they fail.

check_image(path)    -> one frame
check_bracket(paths) -> one exposure bracket

Both return {"verdict": "ok" | "warn" | "reject", "reasons": [str], "metrics": {}}.
Only a file that cannot be decoded stops early; otherwise every check runs and
the result carries every reason with the worst verdict.

In a bracket the dark frame is meant to be dark and the bright one bright, so
check_bracket() counts dark clipping only in the brightest frame and bright
clipping only in the darkest. Solid black or white blocks follow the same rule.
Blur counts only in the middle exposure: the score was tuned on middle frames only.
"""

import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

# replace with processing/chromaraw when it exists
from core.prototype import brightness, jpeg_is_truncated, load_image, read_exif

# ---- Thresholds (starting values; calibrate on real brackets) ----------------

ANALYSIS_LONG_SIDE = 1024       # px; every check runs on this downscaled copy

# Blur: width of the edges in the sharpest tile of a grid, in pixels of the analysis
# copy. How these were chosen: docs/blur_metric_evaluation.md
BLUR_GRID = 4                   # 4x4 tiles
BLUR_WARN_ABOVE = 1.10
BLUR_REJECT_ABOVE = 2.0
EDGE_REACH = 8                  # px on each side of an edge where its brightness step is measured
EDGE_MIN_STEP = 2.0             # grey levels; weaker steps are not edges...
EDGE_MIN_STEP_NOISE = 10.0      # ...nor are steps below this many times the noise
EDGE_MIN_COUNT = 30             # edge pixels a tile needs in each direction to be judged

# Exposure: fraction of pixels clipped at either end.
DARK_LEVEL = 5                  # pixel value <= this counts as clipped dark
BRIGHT_LEVEL = 250              # pixel value >= this counts as clipped bright
DARK_WARN_FRACTION = 0.30
BRIGHT_WARN_FRACTION = 0.20

# Missing region: one connected block of a single constant colour.
MISSING_REJECT_FRACTION = 0.05  # block larger than this share of the frame
# The block must also fill this share of its bounding box. Lost data comes as
# solid bands or rectangles; blown windows and crushed shadows are also constant
# (255 or 0) but irregular, and those belong to the exposure check.
MISSING_MIN_BOX_FILL = 0.90

# Bracket completeness.
MIN_BRACKET_FRAMES = 3
MIN_EV_SPREAD_STOPS = 1.5

JPEG_EXTS = {".jpg", ".jpeg"}

_RANK = {"ok": 0, "warn": 1, "reject": 2}


def _worst(a, b):
    return a if _RANK[a] >= _RANK[b] else b


def _analysis_copy(img):
    """Downscale so the long side is ANALYSIS_LONG_SIDE (never upscale)."""
    h, w = img.shape[:2]
    scale = ANALYSIS_LONG_SIDE / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (round(w * scale), round(h * scale)),
                         interpolation=cv2.INTER_AREA)
    return img


def _tiles(h, w):
    """Row and column slices of the BLUR_GRID x BLUR_GRID tiles."""
    for row in range(BLUR_GRID):
        for col in range(BLUR_GRID):
            yield (slice(row * h // BLUR_GRID, (row + 1) * h // BLUR_GRID),
                   slice(col * w // BLUR_GRID, (col + 1) * w // BLUR_GRID))


def _noise_level(gray):
    """Noise standard deviation (Immerkaer's filter, which cancels most picture detail)."""
    kernel = np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]])
    return float(np.median(np.abs(cv2.filter2D(gray, cv2.CV_32F, kernel)))) / 0.6745 / 6


def edge_width(gray):
    """How wide the edges are, as a blur size (sigma) in analysis-copy pixels. Up = blurrier.

    A step of height A blurred by a Gaussian of size s has the steepest slope
    A / (s * sqrt(2 pi)), so step / slope gives s whatever the contrast. Each tile gets the
    median over its edges in its worse direction, so motion blur counts. The sharpest tile
    is returned, so a frame that is mostly plain wall passes if one tile holds real detail.
    None if no tile has enough clear edges both ways.
    """
    gray = gray.astype(np.float32)
    min_step = max(EDGE_MIN_STEP, EDGE_MIN_STEP_NOISE * _noise_level(gray))
    span = 2 * EDGE_REACH + 1
    widths = []
    for img in (gray, gray.T):            # edges across the rows, then across the columns
        img = np.ascontiguousarray(img)
        slope = np.zeros_like(img)
        slope[:, 1:] = np.abs(np.diff(img, axis=1))
        window = np.ones((1, span), np.uint8)
        step = cv2.dilate(img, window) - cv2.erode(img, window)
        peak = slope >= cv2.dilate(slope, window)          # the steepest point of its neighbourhood
        edge = peak & (step >= min_step)
        width = np.where(edge, step / np.maximum(slope, 1e-6) / math.sqrt(2 * math.pi), np.nan)
        widths.append(width)
    widths[1] = widths[1].T
    best = None
    for rows, cols in _tiles(*gray.shape):
        worse = 0.0
        for width in widths:
            found = width[rows, cols]
            found = found[~np.isnan(found)]
            if found.size < EDGE_MIN_COUNT:
                break
            worse = max(worse, float(np.median(found)))
        else:
            best = worse if best is None else min(best, worse)
    return best


def _largest_constant_block(rgb8):
    """Largest connected block of one exact colour that looks like lost data.

    Returns (fraction_of_frame, colour) or (0.0, None).
    """
    h, w = rgb8.shape[:2]
    total = h * w
    packed = (rgb8[..., 0].astype(np.uint32) << 16
              | rgb8[..., 1].astype(np.uint32) << 8
              | rgb8[..., 2].astype(np.uint32))
    values, counts = np.unique(packed, return_counts=True)
    best_fraction, best_colour = 0.0, None
    # Only a colour covering enough pixels overall can form a big enough block.
    for value in values[counts > total * MISSING_REJECT_FRACTION]:
        mask = (packed == value).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        for label in range(1, n):  # label 0 is the background
            area = stats[label, cv2.CC_STAT_AREA]
            box = stats[label, cv2.CC_STAT_WIDTH] * stats[label, cv2.CC_STAT_HEIGHT]
            if area / box >= MISSING_MIN_BOX_FILL and area / total > best_fraction:
                best_fraction = area / total
                v = int(value)
                best_colour = (v >> 16, (v >> 8) & 255, v & 255)
    return best_fraction, best_colour


def _result(findings, metrics):
    verdict = "ok"
    for severity, _kind, _reason in findings:
        verdict = _worst(verdict, severity)
    return {"verdict": verdict, "reasons": [reason for _s, _k, reason in findings], "metrics": metrics}


def check_image(path):
    """Inspect one frame. See the module docstring for the result shape."""
    return _result(*_inspect(path))


def _inspect(path):
    """-> ([(verdict, kind, reason)], metrics). Kind "dark" or "bright" marks what is
    normal in the dark or bright frame of a bracket, "blur" what counts only in the middle
    one; every other kind is None."""
    path = Path(path)
    findings, metrics = [], {}

    # 1. Corrupt: the only check that stops early.
    try:
        img = load_image(path, half_size=True)  # RGB float32, 0-255
    except Exception as exc:
        return [("reject", None, f"corrupt: file could not be decoded ({exc})")], metrics

    if path.suffix.lower() in JPEG_EXTS and jpeg_is_truncated(path.read_bytes()):
        findings.append(("reject", None, "corrupt: file is truncated (no JPEG end marker)"))
        metrics["truncated"] = True

    img = _analysis_copy(img)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    metrics["mean_level"] = round(float(gray.mean()), 2)

    # 2. Blur.
    width = edge_width(gray)
    metrics["edge_width"] = None if width is None else round(width, 3)
    if width is None:
        findings.append(("warn", "blur", "blur: too little clear detail to judge the sharpness"))
    elif width > BLUR_REJECT_ABOVE:
        findings.append(("reject", "blur", f"blur: edges are {width:.2f} px wide "
                                           f"(reject above {BLUR_REJECT_ABOVE:g})"))
    elif width > BLUR_WARN_ABOVE:
        findings.append(("warn", "blur", f"blur: edges are {width:.2f} px wide "
                                         f"(warn above {BLUR_WARN_ABOVE:g})"))

    # 3. Exposure.
    dark = float((gray <= DARK_LEVEL).mean())
    bright = float((gray >= BRIGHT_LEVEL).mean())
    metrics["dark_fraction"] = round(dark, 4)
    metrics["bright_fraction"] = round(bright, 4)
    if dark > DARK_WARN_FRACTION:
        findings.append(("warn", "dark", f"exposure: {dark:.0%} of pixels are clipped dark"))
    if bright > BRIGHT_WARN_FRACTION:
        findings.append(("warn", "bright", f"exposure: {bright:.0%} of pixels are clipped bright"))

    # 4. Missing region.
    rgb8 = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    block, colour = _largest_constant_block(rgb8)
    metrics["constant_block_fraction"] = round(block, 4)
    if block > MISSING_REJECT_FRACTION:
        kind = "dark" if max(colour) <= DARK_LEVEL else "bright" if min(colour) >= BRIGHT_LEVEL else None
        findings.append(("reject", kind, f"missing region: {block:.0%} of the frame is one "
                                         f"solid block of colour {colour}"))

    return findings, metrics


def _exposure_levels(paths):
    """Relative exposure of every frame from EXIF, or None if any frame lacks it."""
    levels = []
    for path in paths:
        try:
            _, exposure, f_number, iso = read_exif(path)
        except Exception:
            return None
        level = brightness({"exposure": exposure, "f_number": f_number, "iso": iso})
        if not level:  # None (missing EXIF) or 0
            return None
        levels.append(level)
    return levels


def _ev_spread(levels):
    """Stops between the darkest and brightest frame, or None if EXIF is missing."""
    if levels is None:
        return None
    if len(levels) < 2:
        return 0.0
    return math.log2(max(levels) / min(levels))


def check_bracket(paths):
    """Inspect one exposure bracket: completeness, then every frame."""
    paths = [Path(p) for p in paths]
    verdict, reasons = "ok", []
    metrics = {"frame_count": len(paths), "ev_spread": None, "frames": {}}

    if len(paths) == 1:
        path = paths[0]
        result = check_image(path)
        metrics["frames"][path.name] = result["metrics"]
        return {"verdict": result["verdict"], "metrics": metrics,
                "reasons": [f"{path.name}: {reason}" for reason in result["reasons"]]}

    if len(paths) < MIN_BRACKET_FRAMES:
        verdict = "warn"
        reasons.append(f"incomplete bracket: {len(paths)} photo{'' if len(paths) == 1 else 's'}, "
                       f"need {MIN_BRACKET_FRAMES}")

    levels = _exposure_levels(paths)
    spread = _ev_spread(levels)
    if spread is None:
        verdict = "warn"
        reasons.append("incomplete bracket: exposure data missing, "
                       "EV spread could not be measured")
    else:
        metrics["ev_spread"] = round(spread, 2)
        if spread < MIN_EV_SPREAD_STOPS:
            verdict = "warn"
            reasons.append(f"incomplete bracket: EV spread {spread:.1f} stops, "
                           f"need {MIN_EV_SPREAD_STOPS:g}")

    inspected = [_inspect(path) for path in paths]
    # Which frame should be dark, middle and bright: by EXIF exposure, else by measured brightness.
    order = [(0 if levels is None else levels[i], found[1].get("mean_level", 0.0))
             for i, found in enumerate(inspected)]
    ranked = sorted(range(len(paths)), key=order.__getitem__)
    # The one frame in which each kind counts.
    counts_in = {"dark": ranked[-1], "bright": ranked[0], "blur": ranked[len(ranked) // 2]} if ranked else {}
    for i, (path, (findings, frame_metrics)) in enumerate(zip(paths, inspected)):
        counted = [f for f in findings if counts_in.get(f[1], i) == i]
        result = _result(counted, frame_metrics)
        metrics["frames"][path.name] = result["metrics"]
        verdict = _worst(verdict, result["verdict"])
        reasons.extend(f"{path.name}: {reason}" for reason in result["reasons"])

    return {"verdict": verdict, "reasons": reasons, "metrics": metrics}


def flag_missing_exposure(result, frame_count, shoot_counts):
    """A check_bracket() result, with a warning added if the bracket has fewer frames than
    most of its shoot (4 where the others have 5). `shoot_counts`: frames in every bracket."""
    if frame_count == 1:
        return result
    usual = max(Counter(n for n in shoot_counts if n > 1).items(), key=lambda item: (item[1], item[0]))[0]
    if frame_count >= usual:
        return result
    reason = f"one exposure may be missing: {frame_count} photos, the other brackets have {usual}"
    return {**result, "verdict": _worst(result["verdict"], "warn"), "reasons": [reason, *result["reasons"]]}


def _plain(reason):
    """One gate reason in everyday words."""
    if reason.startswith("one exposure may be missing"):
        return reason[0].upper() + reason[1:]
    if reason.startswith("incomplete bracket: exposure data missing"):
        return "The photos carry no exposure details, so their brightness steps can't be checked"
    if reason.startswith("incomplete bracket: EV spread"):
        return f"The photos are only {reason.split()[4]} stops apart: too alike for a good merge"
    if reason.startswith("incomplete bracket"):
        return f"Only {reason.split()[2]} photo(s); a bracket needs at least {MIN_BRACKET_FRAMES}"
    name, _sep, detail = reason.partition(": ")
    share = next((word for word in detail.split() if word.endswith("%")), "")
    if detail.startswith("corrupt: file is truncated"):
        return f"{name} is cut off: the file is incomplete"
    if detail.startswith("corrupt"):
        return f"{name} is damaged and can't be read"
    if detail.startswith("blur: too little"):
        return f"{name} has too little clear detail to check its sharpness"
    if detail.startswith("blur"):
        return f"{name} {'is too blurred to use' if 'reject' in detail else 'looks blurred'}"
    if detail.endswith("clipped dark"):
        return f"Even the brightest photo ({name}) is very dark: {share} of it is black"
    if detail.endswith("clipped bright"):
        return f"Even the darkest photo ({name}) is overexposed: {share} of it is white"
    if detail.startswith("missing region"):
        return f"Part of {name} looks lost: {share} of it is one flat block of colour"
    return reason


def plain_reasons(result):
    """The reasons of a check_bracket() result in everyday words, for the app."""
    return [_plain(reason) for reason in result["reasons"]]
