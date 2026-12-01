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

This corrects camera movement only. Things that move in the scene need de-ghosting,
which does not exist yet.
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
# Off: its values are guesses not validated on independent photos, and it trusts SceneSense, which
# called 10% of outdoor ADE20K photos interiors (1 Dec 2026). Turn on only after both are settled.
DARK_ROOM_LIFT = False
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
