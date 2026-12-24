"""Prepare one photo for the same enhancement and export stages as HDR jobs."""

import numpy as np
import rawpy

from core.prototype import RAW_EXTS, brighten_if_dark_room, focal_px, load_image, read_focal_35mm
from core.truevertical import correct_perspective_with_diagnostics


def prepare_single(path, half_size, straighten=True, progress=None, preview=None):
    """`progress` and `preview` are as in prototype.fuse_to_image(); a single photo has no merge,
    so its first preview is the photo as it was read."""
    def report(step, status, note=""):
        if progress:
            progress(step, status, note)

    report("read", "running", path.name)
    if path.suffix.lower() in RAW_EXTS:
        # A single RAW needs the normal camera rendering, including auto brightness.
        with rawpy.imread(str(path)) as raw:
            image = raw.postprocess(use_camera_wb=True, output_bps=8, half_size=half_size)
    else:
        image = load_image(path, half_size).astype(np.uint8)
    height, width = image.shape[:2]
    report("read", "done", f"Single photo, {width}×{height}")
    if preview:
        preview("read", image)
    for step in ("align", "merge"):
        report(step, "skipped", "Single photo")
    note = None
    if straighten:
        report("straighten", "running")
        focal = focal_px(read_focal_35mm(path), width, height)
        image, diag = correct_perspective_with_diagnostics(image, focal)
        note = (f"perspective {diag['correction_deg']:.1f} deg"
                if diag["applied"] else f"no perspective ({diag['reason']})")
        report("straighten", "done", note)
        if preview and diag["applied"]:
            preview("straighten", image)
    else:
        report("straighten", "skipped", "off")
    return brighten_if_dark_room(image), note
