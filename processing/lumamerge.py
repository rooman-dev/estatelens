"""LumaMerge: frame alignment and dark-room lift (the first parts of LumaMerge to leave core/prototype.py).

    align_frames(images) -> AlignResult(images, uncertain, methods)
    lift_dark_room(rgb, interior) -> rgb

Frames of a hand-held bracket are shifted and slightly rotated against each other.
Merging them without lining them up first gives ghosts (double edges).

For every frame except the reference (the middle exposure):
  1. Both frames are brought to a comparable brightness from the float data. Casting
     a very dark frame to 8 bits first, as AlignMTB needs, throws its detail away.
  2. Several candidate movements are estimated: none, AlignMTB (shift only), and two
     fits to matched SIFT features (shift + rotation + scale, and a homography).
  3. Movements a hand-held camera can't make between two shots are rejected.
  4. The candidates are compared by edge agreement (how well edge positions and
     directions coincide), a measurement none of them was fitted to. "None" is a
     candidate, so alignment never knowingly makes a frame worse.
  5. If the winner can't be confirmed, the frame is kept but reported as uncertain, so
     the user is warned instead of silently getting a ghosted photo.
Finally all frames are cropped to the area every frame covers (no dark edge strips).

This corrects camera movement only. Things that move in the scene (people, leaves,
curtains, cars) are handled by de-ghosting:

    remove_ghosts(images) -> GhostResult(images, fractions, skipped)

For every frame except the reference (again the middle exposure):
  1. Learn how the reference's brightness maps to this frame's, per colour channel, by
     matching their brightness distributions (an intensity mapping function). Moving
     things cover a small part of the frame, so they barely affect the mapping.
  2. Predict this frame from the reference through that mapping. Where nothing moved,
     prediction and frame agree up to noise.
  3. Where they disagree by far more than the noise, something moved. Clipped values
     (near black or white) can't show movement, so both are clipped to the same range
     first. Thin lines (left by sub-pixel alignment) and specks (noise) are removed.
  4. In those areas the frame's pixels are replaced by the prediction, blended softly,
     so every frame shows the scene as the reference saw it and the merge can't ghost.
     If too much of a frame differs, something else is wrong (alignment, a flash): the
     frame is left alone and the user is told.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

WORK_LONG_EDGE = 1600         # movement is estimated on copies this size at most
SIFT_FEATURES = 4000
MATCH_RATIO = 0.75            # Lowe's ratio test
RANSAC_PX = 2.0               # at work size
MIN_INLIERS = 15              # fewer matching points than this can agree by chance
MIN_SPREAD = 0.10             # inliers must span this fraction of the frame in both directions
# Limits of hand-held movement between two shots of one bracket.
MAX_SHIFT = 0.15              # fraction of the long edge
MAX_ROTATION_DEG = 6.0
MAX_SCALE_CHANGE = 0.08
# A tilt of MAX_ROTATION_DEG changes the homography's w term by tan(angle) x side / focal length; with the
# focal length TrueVertical assumes (0.6 x long side) that is this much across the frame.
MAX_PERSPECTIVE = float(np.tan(np.radians(MAX_ROTATION_DEG)) / 0.6)
MTB_BITS = 6                  # AlignMTB pyramid levels: shifts up to 63 px
MIN_GAIN = 0.02               # a candidate must beat a simpler one by this relative margin
MIN_AGREEMENT = 0.06         # 5x the best edge agreement of 60 unrelated synthetic pairs (0.012); chance is ~0
MAX_CROP_LOSS = 0.30          # never crop away more of the frame than this
# Final check after alignment: how far small blocks still sit apart (see block_residual).
MAX_RESIDUAL = 0.0015         # fraction of the long edge (3 px at 2000 px): a visible double edge
BLOCK = 96                    # px at work size
BLOCK_MIN_RESPONSE = 0.12     # phase-correlation peak below this: the block has nothing to compare
MIN_BLOCKS = 6
# Dark rooms (lift_dark_room).
# Off unless the user turns on "Brighten dark rooms": it trusts SceneSense, which called 10% of outdoor
# ADE20K photos interiors (1 Dec 2026). A scene the user corrected is used instead of SceneSense's.
# Checked on 17 real photos (25 Dec 2026): 6 dark rooms gained 4 to 15 of lightness, no window blew out and
# the other 11 stayed as they were. Noise in the shadows at most doubled. 0.8 towards 45 or 50 added little
# to the darkest rooms, and more haze.
DARK_ROOM_L = 40.0            # median lightness (LAB, 0-100) below which a confident interior is lifted
LIFT_STRENGTH = 0.6           # fraction of the distance to DARK_ROOM_L that is closed
MIN_LIFT_GAMMA = 0.55         # strongest lift allowed, so noise in near-black photos isn't exposed


@dataclass
class AlignResult:
    images: list
    uncertain: list = field(default_factory=list)   # indices of frames that could not be confirmed
    methods: list = field(default_factory=list)     # per frame: reference / none / mtb / similarity / homography

    @property
    def note(self):
        """Warning for the user, or None if every frame was lined up."""
        if not self.uncertain:
            return None
        return (f"⚠ {len(self.uncertain)} of {len(self.images)} frames may not line up: "
                "check for double edges")


# ----------------------------------------------------------- comparable views

def _work_view(image, scale):
    """8-bit grey copy with shadows lifted, so dark and bright frames show the same edges."""
    gray = image.mean(axis=2) if image.ndim == 3 else image
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = gray.astype(np.float32)
    low, high = np.percentile(gray, (0.5, 99.5))
    if high - low < 1e-6:
        return np.zeros(gray.shape, np.uint8)
    stretched = np.clip((gray - low) / (high - low), 0, 1)
    middle = float(np.median(stretched))
    if middle > 1e-4:    # bring the median to mid grey; limited so noise isn't all that remains
        stretched = stretched ** np.clip(np.log(0.45) / np.log(min(middle, 0.99)), 0.25, 4.0)
    return cv2.createCLAHE(3.0, (8, 8)).apply((stretched * 255).astype(np.uint8))


def _edges(gray):
    """Unit gradient vectors weighted to 0 where there is no edge. Ignores how strong an edge is,
    because the same edge has very different contrast in a dark and a bright exposure."""
    blurred = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.5)
    gx, gy = cv2.Sobel(blurred, cv2.CV_32F, 1, 0), cv2.Sobel(blurred, cv2.CV_32F, 0, 1)
    magnitude = np.hypot(gx, gy)
    floor = max(float(np.percentile(magnitude, 85)), 8.0)
    strong = magnitude >= floor
    safe = np.maximum(magnitude, 1e-6)
    return (np.where(strong, gx / safe, 0).astype(np.float32),
            np.where(strong, gy / safe, 0).astype(np.float32))


def edge_agreement(reference_edges, gray, matrix):
    """How well `gray`, moved by `matrix`, matches the reference: ~0 chance, 1 identical.

    Double-angle comparison of edge directions, so an edge that reverses polarity
    (a window brighter than its frame in one exposure, clipped in another) still counts.
    Edges that exist in only one frame (clipped or black in the other) carry no vote
    beyond the normalisation by the frame with fewer edges.
    """
    rx, ry = reference_edges
    h, w = rx.shape
    moved = cv2.warpPerspective(gray, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    covered = cv2.warpPerspective(np.full(gray.shape, 255, np.uint8), matrix, (w, h))
    covered = cv2.erode(covered, np.ones((9, 9), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) == 255
    mx, my = _edges(moved)
    mx, my = mx * covered, my * covered
    a, b = (rx * rx + ry * ry) * covered, mx * mx + my * my
    fewer = min(float(a.sum()), float(b.sum()))
    if fewer < 200:
        return 0.0
    dot = rx * mx + ry * my
    both = (a > 0) & (b > 0)
    overlap = float((2 * dot[both] ** 2 - 1).sum())      # cos(2 * angle between directions)
    # Same-place edges by chance cost nothing on average: their directions are unrelated.
    return max(0.0, overlap / fewer)


# ----------------------------------------------------------- candidate movements

def plausible(matrix, width, height):
    """Could a hand-held camera have moved like this between two shots?"""
    if matrix is None or not np.all(np.isfinite(matrix)) or abs(matrix[2, 2]) < 1e-9:
        return False
    m = matrix / matrix[2, 2]
    if abs(m[2, 0]) * width > MAX_PERSPECTIVE or abs(m[2, 1]) * height > MAX_PERSPECTIVE:
        return False
    corners = np.float64([[0, 0], [width, 0], [width, height], [0, height]])
    moved = cv2.perspectiveTransform(corners[None], m)[0]
    if np.abs(moved - corners).max() > 2 * MAX_SHIFT * max(width, height):
        return False
    if np.abs(moved.mean(axis=0) - corners.mean(axis=0)).max() > MAX_SHIFT * max(width, height):
        return False
    scale = np.sqrt(abs(np.linalg.det(m[:2, :2])))
    rotation = np.degrees(np.arctan2(m[1, 0] - m[0, 1], m[0, 0] + m[1, 1]))
    return abs(scale - 1) <= MAX_SCALE_CHANGE and abs(rotation) <= MAX_ROTATION_DEG


def _feature_matrices(ref, gray):
    """Movements gray -> ref fitted to matched SIFT features: [(method, 3x3 matrix)]."""
    sift = cv2.SIFT_create(nfeatures=SIFT_FEATURES, contrastThreshold=0.02)
    kp_ref, d_ref = sift.detectAndCompute(ref, None)
    kp, d = sift.detectAndCompute(gray, None)
    if d_ref is None or d is None or len(d_ref) < 2 or len(d) < 2:
        return []
    pairs = cv2.BFMatcher().knnMatch(d, d_ref, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < MATCH_RATIO * p[1].distance]
    height, width = ref.shape
    limit = MAX_SHIFT * max(width, height) * 1.5
    src = np.float32([kp[m.queryIdx].pt for m in good]).reshape(-1, 2)
    dst = np.float32([kp_ref[m.trainIdx].pt for m in good]).reshape(-1, 2)
    near = np.abs(src - dst).max(axis=1) <= limit if len(src) else np.zeros(0, bool)
    src, dst = src[near], dst[near]
    if len(src) < MIN_INLIERS:
        return []
    found = []
    affine, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX,
                                               maxIters=5000, confidence=0.999)
    if affine is not None:
        found.append(("similarity", np.vstack([affine, [0, 0, 1]]), mask))
    homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_PX, maxIters=5000, confidence=0.999)
    if homography is not None:
        found.append(("homography", homography, mask))
    kept = []
    for method, matrix, mask in found:
        points = dst[mask.ravel().astype(bool)]
        if len(points) < MIN_INLIERS or not plausible(matrix, width, height):
            continue
        spread = np.percentile(points, 95, axis=0) - np.percentile(points, 5, axis=0)
        if (spread >= MIN_SPREAD * np.array([width, height])).all():
            kept.append((method, matrix))
    return kept


def estimate_movement(ref, gray):
    """-> (matrix gray->ref, method, agreement, confirmed). Both are _work_view() images."""
    height, width = ref.shape
    ref_edges = _edges(ref)
    identity = np.eye(3)
    candidates = [("none", identity)]
    dx, dy = cv2.createAlignMTB(MTB_BITS).calculateShift(ref, gray)
    candidates.append(("mtb", np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], float)))
    features = _feature_matrices(ref, gray)
    candidates += features

    # Simplest first; a later candidate must be clearly better to replace it.
    best, best_score = candidates[0], edge_agreement(ref_edges, gray, identity)
    for candidate in candidates[1:]:
        if not plausible(candidate[1], width, height):
            continue
        score = edge_agreement(ref_edges, gray, candidate[1])
        if score > best_score * (1 + MIN_GAIN) + 1e-6:
            best, best_score = candidate, score
    confirmed = best_score >= MIN_AGREEMENT
    return best[1], best[0], best_score, confirmed


def block_residual(ref, moved):
    """Median distance (px) that matching small blocks still sit apart, or None if too few can be compared.

    Phase correlation on gradients, block by block. No candidate was fitted to it, and unlike
    one score for the whole frame it notices parallax: near and far objects shift by
    different amounts, which no single movement can undo.
    """
    def gradients(gray):
        g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.2)
        return np.log1p(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)))

    a, b = gradients(ref), gradients(moved)
    window = cv2.createHanningWindow((BLOCK, BLOCK), cv2.CV_32F)
    distances = []
    for y in range(0, a.shape[0] - BLOCK + 1, BLOCK // 2):
        for x in range(0, a.shape[1] - BLOCK + 1, BLOCK // 2):
            p, q = a[y:y + BLOCK, x:x + BLOCK], b[y:y + BLOCK, x:x + BLOCK]
            if min(p.std(), q.std()) < 0.5:
                continue
            (dx, dy), response = cv2.phaseCorrelate(p - p.mean(), q - q.mean(), window)
            if response > BLOCK_MIN_RESPONSE:
                distances.append(np.hypot(dx, dy))
    return float(np.median(distances)) if len(distances) >= MIN_BLOCKS else None


# ----------------------------------------------------------- applying it

def common_rectangle(masks):
    """(top, bottom, left, right) of a rectangle every mask covers, trimming the emptiest side first."""
    valid = np.logical_and.reduce(masks)
    top, bottom, left, right = 0, valid.shape[0], 0, valid.shape[1]
    while bottom - top > 1 and right - left > 1:
        missing = [1 - valid[top, left:right].mean(), 1 - valid[bottom - 1, left:right].mean(),
                   1 - valid[top:bottom, left].mean(), 1 - valid[top:bottom, right - 1].mean()]
        worst = int(np.argmax(missing))
        if missing[worst] <= 0:
            break
        if worst == 0:
            top += 1
        elif worst == 1:
            bottom -= 1
        elif worst == 2:
            left += 1
        else:
            right -= 1
    return top, bottom, left, right


def align_frames(images, crop=True):
    """Line every frame up with the middle one. Frames are float32 RGB of one size.

    The reference frame's pixels are never resampled.
    """
    ref_index = len(images) // 2
    height, width = images[0].shape[:2]
    scale = min(1.0, WORK_LONG_EDGE / max(height, width))
    ref = _work_view(images[ref_index], scale)
    out, methods, uncertain, masks = [], [], [], []
    up = np.diag([1 / scale, 1 / scale, 1.0])
    for i, image in enumerate(images):
        if i == ref_index:
            out.append(image)
            methods.append("reference")
            continue
        matrix, method, _score, confirmed = estimate_movement(ref, _work_view(image, scale))
        methods.append(method)
        moved = cv2.warpPerspective(_work_view(image, scale), matrix, (ref.shape[1], ref.shape[0]),
                                    borderMode=cv2.BORDER_REPLICATE)
        residual = block_residual(ref, moved)
        if not confirmed or (residual is not None and residual > max(1.5, MAX_RESIDUAL * max(ref.shape))):
            uncertain.append(i)
        if method == "none":
            out.append(image)
            continue
        # Work copies are resized, so pixel centres shift by half a pixel: undo it in both directions.
        centre = np.array([[1, 0, 0.5 / scale - 0.5], [0, 1, 0.5 / scale - 0.5], [0, 0, 1]])
        full = centre @ up @ matrix @ np.linalg.inv(up) @ np.linalg.inv(centre)
        out.append(cv2.warpPerspective(image, full, (width, height), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REPLICATE))
        covered = cv2.warpPerspective(np.full((height, width), 255, np.uint8), full, (width, height),
                                      flags=cv2.INTER_LINEAR)
        masks.append(covered == 255)
    if crop and masks:
        top, bottom, left, right = common_rectangle(masks)
        if (bottom - top) * (right - left) >= (1 - MAX_CROP_LOSS) * height * width:
            out = [np.ascontiguousarray(img[top:bottom, left:right]) for img in out]
    return AlignResult(out, uncertain, methods)


# ----------------------------------------------------------- missing middle exposure

MAX_GAP_EV = 5.0              # neighbouring exposures further apart than this leave tones no frame shows well


def middle_exposure(dark, ratio):
    """The frame a camera would have taken halfway between `dark` and one `ratio` times brighter.

    `dark` is a developed RAW, float32 0-255 with rawpy's default tone curve (gamma 2.222, slope 4.5):
    the curve is undone, the light scaled by the square root of `ratio`, and the curve applied again.
    """
    v = dark / 255.0
    light = np.where(v < 0.081, v / 4.5, ((np.maximum(v, 0.081) + 0.099) / 1.099) ** (1 / 0.45))
    light = np.clip(light * np.sqrt(ratio), 0, 1)
    v = np.where(light < 0.018, 4.5 * light, 1.099 * np.maximum(light, 0.018) ** 0.45 - 0.099)
    return (255.0 * v).astype(np.float32)


# ----------------------------------------------------------- only two exposures left

# With two exposures the merge takes a bright sky from the dark frame and everything else from the bright one, and
# that pulls the dark parts next to the sky below black (house 1, photo 12: 19% of the photo). Measured on 17 photos.
UNDERSHOOT = 0.02             # share of the merged photo below black from which it is merged again
FLOOR = 0.7                   # shadows keep at least this share of the bright frame's light ...
FLOOR_FULL, FLOOR_NONE = 100.0, 200.0   # ... in full up to this brightness (0-255), fading to nothing at this one
FLOOR_SOFT = 12.0             # brightness over which the photo passes into the floor, so no edge shows


def merge_two(images, ratio, merge):
    """Merge a dark and a bright exposure (float32 0-255) with `merge`, a function of a list of frames.

    `ratio`: how many times brighter the second one was exposed, or None if that is unknown or they are
    not developed RAWs (see middle_exposure). A merge without the fault is returned as it is.
    """
    merged = merge(images)
    if float((merged.mean(axis=2) < 0).mean()) <= UNDERSHOOT:
        return merged
    dark, bright = sorted(images, key=np.mean)
    if ratio:
        merged = merge([dark, middle_exposure(dark, max(ratio, 1 / ratio)), bright])
    return shadow_floor(merged, bright)


def shadow_floor(merged, bright):
    """`merged` (float32, 0-1), with shadows no darker than the bright frame (0-255) shows them."""
    light = cv2.GaussianBlur(bright.mean(axis=2), (0, 0), max(bright.shape[:2]) / 1000)
    share = FLOOR * np.clip((FLOOR_NONE - light) / (FLOOR_NONE - FLOOR_FULL), 0, 1)
    floor = bright * share[:, :, None]
    weight = np.clip((floor.mean(axis=2) - 255 * merged.mean(axis=2)) / FLOOR_SOFT + 0.5, 0, 1)[:, :, None]
    return (np.maximum(merged, 0) * (1 - weight) + floor / 255 * weight).astype(np.float32)


# ----------------------------------------------------------- de-ghosting

DEGHOST = True
GHOST_WORK_EDGE = 1200        # movement is found on copies this size at most
GHOST_LOW, GHOST_HIGH = 8.0, 247.0   # of 255: values outside count as clipped and can't show movement
GHOST_BLUR_SIGMA = 1.5        # px at work size, before comparing: noise is not movement
GHOST_MIN_DIFF = 18.0         # of 255: smaller differences are never movement
GHOST_NOISE_K = 5.0           # ... nor differences under this many times the frame's noise
GHOST_MIN_AREA = 0.0005       # moving areas smaller than this fraction of the frame are specks
GHOST_MAX_AREA = 0.25         # more than this changed: not movement, leave the frame alone
GHOST_GROW = 0.004            # moving areas are grown by this fraction of the long edge ...
GHOST_FEATHER = 0.004         # ... and their border softened over this much
IMF_LEVELS = 1024             # quantiles used for the intensity mapping


@dataclass
class GhostResult:
    images: list
    fractions: list = field(default_factory=list)   # per frame: share replaced (reference: 0)
    skipped: list = field(default_factory=list)     # indices of frames left alone (too much changed)

    @property
    def moved(self):
        """Share of the frame where any frame had movement (largest single frame)."""
        return max(self.fractions, default=0.0)

    @property
    def note(self):
        """Warning for the user, or None."""
        if not self.skipped:
            return None
        return (f"⚠ {len(self.skipped)} of {len(self.images)} frames changed too much to de-ghost: "
                "check for ghosts")


def intensity_mapping(source, target):
    """-> (source levels, target levels): monotone mapping of one channel's brightness onto another's.

    Matches the two brightness distributions quantile by quantile, so it needs no pixel
    correspondence and moving objects barely change it. Use with np.interp.
    """
    q = np.linspace(0, 100, IMF_LEVELS)
    src, dst = np.percentile(source, q), np.percentile(target, q)
    src, keep = np.unique(src, return_index=True)            # np.interp needs increasing x
    return src, np.maximum.accumulate(dst[keep])


def _predict(reference, mappings):
    return np.dstack([np.interp(reference[:, :, c], *mappings[c]) for c in range(3)]).astype(np.float32)


def _clean(mask, min_area):
    """Drop thin lines and specks; keep solid areas."""
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    big = np.zeros(count, bool)
    big[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return big[labels].astype(np.uint8)



# Independent noise shrinks by 1 / (2 sigma sqrt(pi)) under a 2-D Gaussian blur.
_BLUR_NOISE_GAIN = 1.0 / (2.0 * GHOST_BLUR_SIGMA * np.sqrt(np.pi))
_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def _noise_sigma(image):
    """Noise standard deviation of a float RGB image (largest colour channel).

    Immerkaer (1996), "Fast noise variance estimation": the kernel cancels flat areas, ramps and
    straight edges, so what's left is mostly noise. Clipped pixels have no noise and are skipped.
    """
    worst = 0.0
    for c in range(image.shape[2]):
        channel = image[:, :, c]
        response = np.abs(cv2.filter2D(channel, -1, _IMMERKAER, borderType=cv2.BORDER_REFLECT))
        usable = ((channel > GHOST_LOW) & (channel < GHOST_HIGH))[1:-1, 1:-1]
        if usable.sum() < 100:
            continue
        # The kernel turns noise of std sigma into std 6 sigma; the median of |that| is 0.6745 * 6 sigma.
        # (Median, not Immerkaer's mean, so real edges and texture barely move it.)
        sigma = float(np.median(response[1:-1, 1:-1][usable])) / (6 * 0.6745)
        worst = max(worst, sigma)
    return worst


def movement_mask(reference, frame, made=False):
    """-> soft mask (float32, 0-1, frame size): where `frame` shows something the reference doesn't.

    Both are float32 RGB 0-255 of one size, already aligned. `made`: the reference is a
    middle_exposure(), so far darker than a bright `frame` that colours clip one after the other.
    """
    height, width = frame.shape[:2]
    scale = min(1.0, GHOST_WORK_EDGE / max(height, width))
    small = [cv2.resize(x, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else x
             for x in (reference, frame)]
    ref, frm = small
    mappings = [intensity_mapping(ref[:, :, c], frm[:, :, c]) for c in range(3)]      # reference -> frame
    back = [intensity_mapping(frm[:, :, c], ref[:, :, c]) for c in range(3)]          # frame -> reference
    # Compared on the reference's brightness scale, so a dark frame's differences aren't tiny
    # just because the frame is dark. Each colour separately: a purple coat on a grey wall can
    # have the same average brightness as the wall.
    in_ref = _predict(frm, back)
    if made:        # a clipped colour only says "at least this bright": movement if the reference is darker
        at_least = np.array([np.interp(GHOST_HIGH, *back[c]) for c in range(3)], np.float32)
        in_ref = np.where(frm >= GHOST_HIGH, np.maximum(ref, at_least), in_ref)
    in_ref = cv2.GaussianBlur(in_ref, (0, 0), GHOST_BLUR_SIGMA)
    ref_blur = cv2.GaussianBlur(np.clip(ref, GHOST_LOW, GHOST_HIGH), (0, 0), GHOST_BLUR_SIGMA)
    in_ref = np.clip(in_ref, GHOST_LOW, GHOST_HIGH)
    diff = np.abs(in_ref - ref_blur).max(axis=2)
    # Where the frame itself is clipped its brightness says nothing: no evidence either way.
    clipped = ((frm <= GHOST_LOW) | (frm >= GHOST_HIGH)).all(axis=2)
    diff[clipped] = 0
    # Noise is measured in each picture on its own, never from the differences: if the whole
    # frame changed, the differences' median would be huge and hide the change it should reveal.
    noise = np.hypot(_noise_sigma(_predict(frm, back)), _noise_sigma(ref)) * _BLUR_NOISE_GAIN
    mask = (diff > max(GHOST_MIN_DIFF, GHOST_NOISE_K * noise)).astype(np.uint8)
    mask = _clean(mask, GHOST_MIN_AREA * mask.size)
    long_edge = max(mask.shape)
    grow = max(1, round(GHOST_GROW * long_edge))
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), max(0.5, GHOST_FEATHER * long_edge))
    if scale < 1:
        soft = cv2.resize(soft, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.clip(soft, 0, 1), mappings


def remove_ghosts(images, made=False):
    """Make every frame agree with the middle one where something moved. Float32 RGB 0-255, one size.

    The reference frame is never changed, and neither is any pixel outside a moving area.
    `made`: the middle one is a middle_exposure().
    """
    ref_index = len(images) // 2
    out, fractions, skipped = [], [], []
    for i, image in enumerate(images):
        if i == ref_index:
            out.append(image)
            fractions.append(0.0)
            continue
        soft, mappings = movement_mask(images[ref_index], image, made)
        fraction = float((soft > 0.5).mean())
        if fraction > GHOST_MAX_AREA:
            out.append(image)
            fractions.append(0.0)
            skipped.append(i)
            continue
        fractions.append(fraction)
        if fraction == 0.0 and not soft.any():
            out.append(image)
            continue
        rows = np.flatnonzero(soft.any(axis=1))                # predict only where it's needed
        top, bottom = rows[0], rows[-1] + 1
        band = _predict(images[ref_index][top:bottom], mappings)
        blended = image.copy()
        alpha = soft[top:bottom, :, None]
        blended[top:bottom] = image[top:bottom] * (1 - alpha) + band * alpha
        out.append(blended)
    return GhostResult(out, fractions, skipped)


# ----------------------------------------------------------- dark rooms

def lift_dark_room(rgb, interior):
    """Brighten a room that came out dark. RGB uint8 in and out.

    Only for confident interiors: an exterior's darkness may be dusk or night, which must
    stay dark (AeroSwap also relies on it). A gamma curve on lightness moves the median part of
    the way to DARK_ROOM_L; black stays black and white stays white, so windows don't clip.
    """
    if not interior:
        return rgb
    small = cv2.resize(rgb, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA) if min(rgb.shape[:2]) > 64 else rgb
    median = float(np.median(cv2.cvtColor(small, cv2.COLOR_RGB2LAB)[:, :, 0])) / 2.55
    if not 1.0 < median < DARK_ROOM_L:
        return rgb
    wanted = median + LIFT_STRENGTH * (DARK_ROOM_L - median)
    gamma = max(MIN_LIFT_GAMMA, np.log(wanted / 100) / np.log(median / 100))
    curve = (255 * (np.arange(256) / 255.0) ** gamma + 0.5).astype(np.uint8)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = curve[lab[:, :, 0]]
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
