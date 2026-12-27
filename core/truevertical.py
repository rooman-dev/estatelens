"""Perspective correction for architectural photos (Rooman's prototype).

A proposal for Hadeed's processing/ module; he may move or rewrite it.

Method: detect near-vertical line segments, find the point they converge to
(the vertical vanishing point), then rotate a virtual camera until that point
is at infinity straight up: H = K R K^-1. Verticals come out exactly parallel
for any focal length guess; the guess only changes how horizontals and
proportions are stretched. Finally crop the largest rectangle with the
original aspect ratio that contains no empty warp border.

    correct_perspective(image) -> image
    correct_perspective_with_diagnostics(image) -> (image, diagnostics)
"""

import math
from dataclasses import dataclass, replace
from itertools import combinations

import cv2
import numpy as np

WORK_SIZE = 1500              # long side (px) for line detection
MIN_LINE_FRAC = 0.05          # shortest line kept, as a fraction of the work image height
NEAR_VERTICAL_DEG = 20.0      # lines within this angle of vertical are candidates
INLIER_DEG = 1.5              # a line "agrees" with a vanishing point within this angle
SNAP_PX = 2.0                 # edge pixels this close to a Hough segment are used to refine it
GAP_PX = 5.0                  # ... as long as they connect to it with gaps no longer than this
REFINE_ITERS = 4
RANSAC_ITERS = 500
MIN_INLIERS = 4
# Larger corrections are almost always wrong detections (leaning trees, sheds, stairs).
# Was 30. On 16 real brackets (28 Nov 2026) the largest good correction was 10.6 deg,
# and every correction of 16.6 deg or more visibly damaged the photo. Real-estate
# photographers keep the camera roughly level. Chosen on those 16 photos: confirm on new shoots.
MAX_CORRECTION_DEG = 15.0
# After warping, the re-measured lines must not be less vertical than before (beyond this).
NO_WORSE_TOLERANCE_DEG = 0.1
MIN_CORRECTION_DEG = 0.1      # below this, skip the warp to avoid resampling blur
MIN_CROP_FRAC = 0.6           # refuse corrections that keep less of the image than this
CROP_MARGIN_PX = 2            # keep bicubic interpolation away from the empty border
DEFAULT_FOCAL_FRAC = 0.6      # focal length guess, as a fraction of the long side; pass the real one if known
STABILITY_CHECK = True        # apply only corrections that survive tiny changes to the picture
AGREE_DEG = 1.0               # ... i.e. every re-estimate within this of the first (2x the 0.5 deg target)


# --- line detection -------------------------------------------------------------

def _to_gray8(image):
    gray = image
    if gray.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if gray.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        gray = cv2.cvtColor(gray, code)  # channel order barely matters for edges
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return gray


def _near_line_candidates(edges, origin, u):
    """Edge pixels that could be within SNAP_PX of the line, in the same row-major order as np.nonzero.

    For a line with direction u, a pixel at perpendicular distance d lies |d| / |u_y|
    pixels from the line horizontally, on its own row. So instead of measuring every
    edge pixel in the image, read a narrow horizontal window on each row: same pixels
    (the exact SNAP_PX test is still applied afterwards), a few % of the work.
    Returns None for lines too far from vertical to use this (caller scans everything).
    """
    if abs(u[1]) < 0.5:                       # more than 60 deg from vertical: not our case
        return None
    h, w = edges.shape
    half = math.ceil(SNAP_PX / abs(u[1])) + 1  # +1 covers rounding of the window centre
    rows = np.arange(h)
    centre = np.rint(origin[0] + (rows - origin[1]) * u[0] / u[1]).astype(np.int64)
    cols = centre[:, None] + np.arange(-half, half + 1)[None, :]
    inside = (cols >= 0) & (cols < w)
    rr = np.broadcast_to(rows[:, None], cols.shape)
    hit = np.zeros(cols.shape, bool)
    hit[inside] = edges[rr[inside], cols[inside]] > 0
    ys, xs = rr[hit], cols[hit]
    return np.column_stack([xs, ys]).astype(np.float64)


def _refine_segment(seg, edge_pts, edges=None):
    """Sub-pixel angle: fit a line through all the connected edge pixels along a Hough segment.

    Hough endpoints are whole pixels, and a slightly slanted edge is a pixel
    staircase that Hough splits into short, exactly vertical pieces, so its
    angles are useless below ~0.75 deg. Here each segment grows along its line
    through connected edge pixels (gaps <= GAP_PX) until it spans the whole
    staircase, and a line fitted through those pixels recovers the true angle.

    With the `edges` image, only a narrow band around the line is examined
    (_near_line_candidates); the selected pixels are the same as a full scan.
    """
    x1, y1, x2, y2 = seg
    origin = np.array([x1, y1])
    u = np.array([x2 - x1, y2 - y1]) / math.hypot(x2 - x1, y2 - y1)
    t_lo, t_hi = 0.0, math.hypot(x2 - x1, y2 - y1)
    fitted = False
    for _ in range(REFINE_ITERS):
        candidates = None if edges is None else _near_line_candidates(edges, origin, u)
        if candidates is None:
            candidates = edge_pts
        rel = candidates - origin
        across = rel @ np.array([-u[1], u[0]])
        band = np.abs(across) <= SNAP_PX
        pts, t = candidates[band], (rel @ u)[band]
        order = np.argsort(t)   # default kind on purpose: tie order feeds fitLine, and changing it moved results
        pts, t = pts[order], t[order]
        run = np.concatenate([[0], np.cumsum(np.diff(t) > GAP_PX)])
        keep = np.isin(run, run[(t >= t_lo) & (t <= t_hi)])  # runs overlapping the current extent
        if keep.sum() < 10:
            break
        vx, vy, x0, y0 = cv2.fitLine(pts[keep].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        origin, u = np.array([x0, y0]), np.array([vx, vy])
        t_kept = (pts[keep] - origin) @ u
        t_lo, t_hi = float(t_kept.min()), float(t_kept.max())
        fitted = True
    if not fitted:
        return seg
    return np.concatenate([origin + t_lo * u, origin + t_hi * u])


def detect_vertical_segments(image):
    """Near-vertical line segments as an (N, 4) array of x1, y1, x2, y2, full-resolution pixels."""
    gray = _to_gray8(image)
    scale = min(1.0, WORK_SIZE / max(gray.shape))
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    median = float(np.median(gray))
    edges = cv2.Canny(gray, max(10.0, 0.66 * median), max(30.0, 1.33 * median))
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=40,
                            minLineLength=int(MIN_LINE_FRAC * gray.shape[0]), maxLineGap=5)
    if lines is None:
        return np.empty((0, 4))
    segs = lines.reshape(-1, 4).astype(np.float64)
    segs = segs[_angle_from_vertical(segs) <= NEAR_VERTICAL_DEG]
    ys, xs = np.nonzero(edges)
    edge_pts = np.column_stack([xs, ys]).astype(np.float64)
    segs = np.array([_refine_segment(s, edge_pts, edges) for s in segs]).reshape(-1, 4)
    return segs / scale


def line_picture(images):
    """The bracket's aligned exposures merged at line-detection size, to find the lines in.

    The full-size merge is not the same from run to run: it is cut into tiles whose size depends
    on the free memory, and its threads round differently. Neither can be seen in the photo, but
    they add or lose a few weak edges, and that moved one photo's correction between 0.9 and
    1.5 deg. This small merge is never tiled and uses one thread, so the same exposures always
    give the same lines. It takes about 0.1 s.
    """
    scale = min(1.0, WORK_SIZE / max(images[0].shape[:2]))
    small = [cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for image in images]
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        fused = cv2.createMergeMertens().process(small)
    finally:
        cv2.setNumThreads(threads)
    return np.clip(fused * 255, 0, 255).astype(np.uint8)


def _angle_from_vertical(segs):
    dx = segs[:, 2] - segs[:, 0]
    dy = segs[:, 3] - segs[:, 1]
    return np.degrees(np.arctan2(np.abs(dx), np.abs(dy)))


def _lengths(segs):
    return np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])


def _weighted_quantile(values, weights, q):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    idx = np.searchsorted(cumulative, q * cumulative[-1])
    return float(values[order][min(idx, len(values) - 1)])


# --- vanishing point ----------------------------------------------------------------

def _homogeneous_lines(segs):
    ones = np.ones(len(segs))
    lines = np.cross(np.column_stack([segs[:, 0], segs[:, 1], ones]),
                     np.column_stack([segs[:, 2], segs[:, 3], ones]))
    return lines / np.linalg.norm(lines[:, :2], axis=1, keepdims=True)


def _vp_errors(vp, segs):
    """Angle (deg) between each segment and the direction from its midpoint to vp."""
    mid = (segs[:, :2] + segs[:, 2:]) / 2
    seg_dir = segs[:, 2:] - segs[:, :2]
    vp_dir = vp[:2] - mid * vp[2]  # works for a vanishing point at infinity too (vp[2] = 0)
    cos = np.abs(np.sum(seg_dir * vp_dir, axis=1))
    cos /= np.linalg.norm(seg_dir, axis=1) * np.linalg.norm(vp_dir, axis=1) + 1e-12
    return np.degrees(np.arccos(np.clip(cos, 0.0, 1.0)))


def _fit_vp(lines, weights):
    """Least-squares intersection of lines: the vp minimising weighted line-point distance."""
    _, _, vt = np.linalg.svd(lines * np.sqrt(weights)[:, None])
    return vt[-1]


def find_vertical_vp(segs):
    """RANSAC over pairs of lines, then refine on the inliers. Coordinates must be normalised."""
    lines = _homogeneous_lines(segs)
    lengths = _lengths(segs)
    rng = np.random.default_rng(0)  # deterministic: same image, same answer
    best_score, best_inliers = 0.0, None
    for _ in range(RANSAC_ITERS):
        i, j = rng.choice(len(segs), 2, replace=False, p=lengths / lengths.sum())
        vp = np.cross(lines[i], lines[j])
        if np.linalg.norm(vp) < 1e-12:
            continue
        inliers = _vp_errors(vp / np.linalg.norm(vp), segs) < INLIER_DEG
        score = lengths[inliers].sum()
        if score > best_score:
            best_score, best_inliers = score, inliers

    if best_inliers is None or best_inliers.sum() < 2:
        return None, np.zeros(len(segs), bool)
    for _ in range(2):  # refit, re-select inliers, refit
        vp = _fit_vp(lines[best_inliers], lengths[best_inliers])
        best_inliers = _vp_errors(vp, segs) < INLIER_DEG
        if best_inliers.sum() < 2:
            return None, best_inliers
    return _fit_vp(lines[best_inliers], lengths[best_inliers]), best_inliers


def _normalise(segs, w, h):
    """Centre on the principal point (assumed to be the image centre) and scale to ~[-1, 1]
    so the least-squares fit is well conditioned."""
    cx, cy, norm = (w - 1) / 2, (h - 1) / 2, max(h, w) / 2
    return (segs - [cx, cy, cx, cy]) / norm, cx, cy, norm


def measure_verticality(image):
    """Deviation from vertical of the lines in `image` that agree on a common direction.

    Measured by re-detecting lines, independent of how the image was produced, so it
    is an honest benchmark. Only lines agreeing on one vanishing point count, so
    leaning objects (a ladder, a bannister) don't pollute it.
    Returns (length-weighted median deg, 90th percentile deg, line count), or
    (None, None, count) if there are too few lines to judge.
    """
    h, w = image.shape[:2]
    segs = detect_vertical_segments(image)
    if len(segs) < MIN_INLIERS:
        return None, None, len(segs)
    _, inliers = find_vertical_vp(_normalise(segs, w, h)[0])
    return _verticality(segs, inliers)


def _verticality(segs, inliers):
    """measure_verticality's result from lines already detected and fitted (no re-detection)."""
    if inliers.sum() < MIN_INLIERS:
        return None, None, int(inliers.sum())
    angles, weights = _angle_from_vertical(segs[inliers]), _lengths(segs[inliers])
    return (_weighted_quantile(angles, weights, 0.5),
            _weighted_quantile(angles, weights, 0.9), int(inliers.sum()))


# --- homography and crop ------------------------------------------------------------

def _rotation_to_vertical(vp_centered, focal_px):
    """Smallest camera rotation that points the vanishing direction straight down the y axis."""
    direction = np.array([vp_centered[0] / focal_px, vp_centered[1] / focal_px, vp_centered[2]])
    direction /= np.linalg.norm(direction)
    if direction[1] < 0:  # vp and -vp are the same point; pick the one needing less rotation
        direction = -direction
    target = np.array([0.0, 1.0, 0.0])
    axis = np.cross(direction, target)
    angle = math.atan2(np.linalg.norm(axis), float(direction @ target))
    if np.linalg.norm(axis) < 1e-12:
        return np.eye(3), 0.0
    rotation, _ = cv2.Rodrigues(axis / np.linalg.norm(axis) * angle)
    return rotation, math.degrees(angle)


def _largest_rect(quad, aspect):
    """Largest axis-aligned rectangle of the given aspect (w/h) inside a convex quad.

    Each quad edge is a half-plane n.p <= c. A rectangle with centre (cx, cy) and
    half-width a has all corners inside iff n.(cx, cy) + a(|nx| + |ny|/aspect) <= c,
    which is linear in (cx, cy, a). So this is a 3-variable linear programme whose
    optimum lies where 3 constraints meet: try all 4 triples, keep the best feasible one.
    """
    x, y = quad[:, 0], quad[:, 1]
    sign = 1.0 if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0 else -1.0
    rows, bounds = [], []
    for k in range(4):
        (px, py), (qx, qy) = quad[k], quad[(k + 1) % 4]
        ex, ey = qx - px, qy - py
        nx, ny = sign * ey, -sign * ex
        rows.append([nx, ny, abs(nx) + abs(ny) / aspect])
        bounds.append(sign * (ey * px - ex * py))
    rows, bounds = np.array(rows), np.array(bounds)

    best = None
    for triple in combinations(range(4), 3):
        idx = list(triple)
        try:
            cx, cy, a = np.linalg.solve(rows[idx], bounds[idx])
        except np.linalg.LinAlgError:
            continue
        feasible = np.all(rows @ [cx, cy, a] <= bounds + 1e-6 * (1 + np.abs(bounds)))
        if a > 0 and feasible and (best is None or a > best[2]):
            best = (cx, cy, a)
    return best


def _translation(tx, ty):
    return np.array([[1.0, 0, tx], [0, 1.0, ty], [0, 0, 1.0]])


def _variants(image):
    """Copies of the picture that differ in ways that say nothing about the building:
    shifted half a pixel, 95% size, lightly blurred. -> [(image, scale)]"""
    h, w = image.shape[:2]
    shifted = cv2.warpAffine(image, np.float32([[1, 0, 0.5], [0, 1, 0.5]]), (w, h),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    smaller = cv2.resize(image, None, fx=0.95, fy=0.95, interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(image, (0, 0), 0.7)
    return [(shifted, 1.0), (smaller, 0.95), (blurred, 1.0)]


def estimate_correction(image, focal_px=None):
    """Work out the correction without applying it. See module docstring for the method.

    With STABILITY_CHECK, the estimate is repeated on slightly altered copies (_variants) and
    the correction is kept only if every copy also gets one within AGREE_DEG of it. With few
    usable lines, one line found or missed can change the answer completely; such an answer
    depends on luck, not on the building.
    """
    h, w = image.shape[:2]
    focal_px = float(focal_px or DEFAULT_FOCAL_FRAC * max(h, w))
    diag = _estimate_once(image, focal_px)
    if not (STABILITY_CHECK and diag["applied"]):
        return diag
    angles = [diag["correction_deg"]]
    for variant, scale in _variants(image):
        again = _estimate_once(variant, focal_px * scale)
        angles.append(again["correction_deg"] if again["applied"] else None)
    diag["stability_deg"] = angles
    if any(a is None for a in angles[1:]):
        diag.update(applied=False, homography=None, output_size=None,
                    reason=f"unstable: tiny changes to the picture lose the correction ({angles[0]:.1f} deg)")
    elif max(angles) - min(angles) > AGREE_DEG:
        diag.update(applied=False, homography=None, output_size=None,
                    reason=f"unstable: tiny changes to the picture give {min(angles):.1f}-{max(angles):.1f} deg")
    return diag


def _rotation_warp(rotation, w, h, cx, cy, focal_px):
    """(homography, (width, height)) that turns the camera by `rotation` and crops the empty edges."""
    k = np.diag([focal_px, focal_px, 1.0])
    h_full = _translation(cx, cy) @ k @ rotation @ np.linalg.inv(k) @ _translation(-cx, -cy)

    corners = np.array([[0, 0, 1], [w - 1, 0, 1], [w - 1, h - 1, 1], [0, h - 1, 1]], float).T
    warped = h_full @ corners
    if np.any(warped[2] <= 0):
        raise ValueError("warp sends image corners behind the camera")
    quad = (warped[:2] / warped[2]).T

    rect = _largest_rect(quad, w / h)
    if rect is None:
        raise ValueError("no valid crop")
    rcx, rcy, half_w = rect
    out_w = int(2 * half_w) - 2 * CROP_MARGIN_PX
    out_h = int(out_w * h / w)
    return _translation(-(rcx - out_w / 2), -(rcy - out_h / 2)) @ h_full, (out_w, out_h)


def _estimate_once(image, focal_px):
    h, w = image.shape[:2]
    diag = {"applied": False, "reason": None, "focal_px": focal_px, "candidate_lines": 0, "before": None,
            "inlier_lines": 0, "correction_deg": None, "homography": None, "output_size": None,
            "crop_area_frac": None, "fit_residual_deg": None, "stability_deg": None, "rotation": None}

    segs = detect_vertical_segments(image)
    diag["candidate_lines"] = len(segs)
    if len(segs) < MIN_INLIERS:
        diag["reason"] = f"too few near-vertical lines ({len(segs)})"
        diag["before"] = (None, None, len(segs))
        return diag

    segs_norm, cx, cy, norm = _normalise(segs, w, h)
    vp, inliers = find_vertical_vp(segs_norm)
    diag["inlier_lines"] = int(inliers.sum())
    # Same lines and same deterministic fit as measure_verticality(image): reuse, don't re-detect.
    diag["before"] = _verticality(segs, inliers)
    if vp is None or inliers.sum() < MIN_INLIERS:
        diag["reason"] = f"too few lines agree on a vanishing point ({int(inliers.sum())})"
        return diag

    vp_centered = np.array([vp[0] * norm, vp[1] * norm, vp[2]])
    rotation, correction_deg = _rotation_to_vertical(vp_centered, focal_px)
    diag["correction_deg"], diag["rotation"] = correction_deg, rotation
    if correction_deg > MAX_CORRECTION_DEG:
        diag["reason"] = f"correction too large ({correction_deg:.1f} deg); likely wrong lines"
        return diag
    # Nothing to gain: the lines that agree are already as vertical as a correction could make them.
    before_median, before_p90 = diag["before"][0], diag["before"][1]
    if before_median is not None and max(before_median, before_p90) < MIN_CORRECTION_DEG:
        diag["reason"] = "already vertical"
        return diag
    if correction_deg < MIN_CORRECTION_DEG:
        diag["reason"] = "already vertical"
        return diag

    try:
        homography, (out_w, out_h) = _rotation_warp(rotation, w, h, cx, cy, focal_px)
    except ValueError as e:
        diag["reason"] = str(e)
        return diag
    crop_frac = out_w * out_h / (w * h)
    diag["crop_area_frac"] = crop_frac
    if crop_frac < MIN_CROP_FRAC:
        diag["reason"] = f"crop would keep only {crop_frac:.0%} of the image"
        return diag

    inlier_segs = segs[inliers]
    ends = np.vstack([np.column_stack([inlier_segs[:, 0:2], np.ones(len(inlier_segs))]),
                      np.column_stack([inlier_segs[:, 2:4], np.ones(len(inlier_segs))])]).T
    mapped = homography @ ends
    mapped = (mapped[:2] / mapped[2]).T
    n = len(inlier_segs)
    mapped_segs = np.hstack([mapped[:n], mapped[n:]])
    diag["fit_residual_deg"] = _weighted_quantile(_angle_from_vertical(mapped_segs), _lengths(mapped_segs), 0.5)

    diag.update(applied=True, homography=homography, output_size=(out_w, out_h))
    return diag


def correct_perspective_with_diagnostics(image, focal_px=None, lines_from=None):
    """Correct the image and measure the result.

    Returns (image, diagnostics). If the correction is not trustworthy, the input is
    returned unchanged and diagnostics["reason"] says why. residual_deg is measured by
    re-detecting lines on the returned image (the proposal benchmark: <= 0.5 deg).

    Safety check after warping ("never make it worse, only apply what can be checked"):
    the lines are re-measured on the corrected image. If they are less vertical than
    before, or no lines can be found to confirm the result, the original is returned.

    `lines_from` is an optional smaller picture of the same scene (see line_picture): every
    decision is then made on it, and only the finished correction is applied to `image`.
    """
    if lines_from is not None:
        return _correct_like(image, focal_px, lines_from)
    diag = estimate_correction(image, focal_px)
    before = diag["before"]     # measured on the lines the estimate already found
    diag["before_deg"], diag["before_p90_deg"] = before[0], before[1]
    out, after = image, before
    if diag["applied"]:
        warped = cv2.warpPerspective(image, diag["homography"], diag["output_size"],
                                     flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        measured = measure_verticality(warped)
        if measured[0] is None:
            diag.update(applied=False, reason="correction could not be checked: no lines found afterwards")
        elif before[0] is not None and measured[0] > before[0] + NO_WORSE_TOLERANCE_DEG:
            diag.update(applied=False, reason=f"correction made lines less vertical "
                                              f"({before[0]:.2f} -> {measured[0]:.2f} deg); kept original")
        else:
            out, after = warped, measured
    diag["residual_deg"], diag["residual_p90_deg"], diag["residual_lines"] = after
    return out, diag


def _correct_like(image, focal_px, small):
    """Correct `image` exactly as its smaller copy `small` is corrected."""
    h, w = image.shape[:2]
    to_small = np.diag([small.shape[1] / w, small.shape[0] / h, 1.0])
    focal_px = float(focal_px or DEFAULT_FOCAL_FRAC * max(h, w))
    _, diag = correct_perspective_with_diagnostics(small, focal_px * max(small.shape[:2]) / max(h, w))
    diag["focal_px"] = focal_px
    if not diag["applied"]:
        return image, diag
    out_w = int(diag["output_size"][0] * w / small.shape[1])
    homography = np.linalg.inv(to_small) @ diag["homography"] @ to_small
    diag.update(homography=homography, output_size=(out_w, int(out_w * h / w)))
    return cv2.warpPerspective(image, homography, diag["output_size"], flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE), diag


# ------------------------------------------------------------ an angle set by hand

@dataclass(frozen=True)
class Turn:
    """What the automatic step did to one photo, and the direction an angle set by hand turns it in.

    `angle` is positive when it opens the photo at the top, which is what a camera tilted up needs.
    """
    angle: float = 0.0                  # 0 if the photo was left alone
    axis: tuple = (1.0, 0.0, 0.0)       # a plain up/down tilt unless the photo's own lines say more
    focal: float = DEFAULT_FOCAL_FRAC   # as a share of the long side, so it fits any size of the photo
    homography: object = None
    output_size: object = None
    note: str = "no perspective"        # what the automatic step reported

    @classmethod
    def of(cls, diag, shape):
        focal = float(diag.get("focal_px") or DEFAULT_FOCAL_FRAC * max(shape[:2])) / max(shape[:2])
        if not diag["applied"] or diag.get("rotation") is None:
            return cls(focal=focal)
        vector = cv2.Rodrigues(diag["rotation"])[0].ravel()
        angle = float(np.linalg.norm(vector)) * (1 if vector[0] >= 0 else -1)
        return cls(math.degrees(angle), tuple(float(v) for v in vector / angle), focal,
                   diag["homography"], diag["output_size"])

    def automatic(self, image):
        """The automatic result again, from the same picture."""
        if self.homography is None:
            return image
        return cv2.warpPerspective(image, self.homography, self.output_size, flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE)

    def by_hand(self, image, angle):
        """`image` turned by `angle` degrees. Works for any size, also when the automatic step declined."""
        if abs(angle) < MIN_CORRECTION_DEG / 2:
            return image
        h, w = image.shape[:2]
        rotation = cv2.Rodrigues(np.array(self.axis) * math.radians(angle))[0]
        homography, size = _rotation_warp(rotation, w, h, (w - 1) / 2, (h - 1) / 2, self.focal * max(h, w))
        return cv2.warpPerspective(image, homography, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def hand_note(angle):
    """The step's report for an angle set by hand, in the form of the automatic one."""
    if abs(angle) < MIN_CORRECTION_DEG / 2:
        return "no perspective (set to 0 by hand)"
    return f"perspective {angle:.1f} deg by hand"


def straighten(image, focal_px=None, lines_from=None, angle=None, info=None, correct=None):
    """The pipeline step: correct the photo, or turn it by `angle` if that was set by hand.

    Returns (image, note). `info["turn"]`, if a dict is given, gets the Turn either way.
    """
    small = () if lines_from is None else (lines_from,)
    out, diag = (correct or correct_perspective_with_diagnostics)(image, focal_px, *small)
    note = (f"perspective {diag['correction_deg']:.1f} deg"
            if diag["applied"] else f"no perspective ({diag['reason']})")
    turn = replace(Turn.of(diag, image.shape), note=note)
    if info is not None:
        info["turn"] = turn
    if angle is not None:
        return turn.by_hand(image, angle), hand_note(angle)
    return out, note


# ------------------------------------------------------------ a crop set by hand

SIDES = ("left", "right", "top", "bottom")
MIN_KEPT = 30               # percent of the width and of the height that always stays
CROPPED = ", cropped: "     # between the straighten step's report and what was cut off


def cut_words(crop):
    """{"left": percent, ...} in words, "left 2.5%, bottom 8%", or "" if nothing is cut off."""
    return ", ".join(f"{side} {crop[side]:g}%" for side in SIDES if crop.get(side, 0) > 0) if crop else ""


def crop_photo(image, note, crop):
    """The straightened photo without the shares of it that `crop` cuts off, and the step's note with them.

    Without a crop both come back as they are. `note` is None if the photo was not to be straightened.
    """
    words = cut_words(crop)
    if not words:
        return image, note

    def span(size, first, last):
        first = min(max(crop.get(first, 0), 0), 100 - MIN_KEPT)
        last = min(max(crop.get(last, 0), 0), 100 - MIN_KEPT - first)
        return slice(int(size * first / 100), size - int(size * last / 100))
    height, width = image.shape[:2]
    kept = image[span(height, "top", "bottom"), span(width, "left", "right")].copy()
    return kept, f"{note or 'no perspective (off)'}{CROPPED}{words}"


def correct_perspective(image, focal_px=None):
    """Make near-vertical architectural lines truly vertical, then crop the empty edges."""
    return correct_perspective_with_diagnostics(image, focal_px)[0]
