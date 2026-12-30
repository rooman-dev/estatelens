"""Prepare one photo for the same enhancement and export stages as HDR jobs."""

import numpy as np
import rawpy

from core.image_io import file_type
from core.prototype import RAW_EXTS, focal_px, load_image, read_focal_35mm
from core.truevertical import correct_perspective_with_diagnostics, crop_photo, cut_words, straighten as straighten_step


def prepare_single(path, half_size, straighten=True, progress=None, preview=None, *, angle=None, info=None,
                   crop=None):
    """`progress`, `preview`, `angle`, `info` and `crop` are as in prototype.fuse_to_image(); a single photo has no merge,
    so its first preview is the photo as it was read."""
    def report(step, status, note=""):
        if progress:
            progress(step, status, note)

    report("read", "running", path.name)
    if file_type(path) in RAW_EXTS:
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
    if straighten or angle is not None or cut_words(crop):
        report("straighten", "running")
        if straighten or angle is not None:
            focal = focal_px(read_focal_35mm(path), width, height)
            image, note = straighten_step(image, focal, angle=angle, info=info,
                                          correct=correct_perspective_with_diagnostics)
        image, note = crop_photo(image, note, crop)
        report("straighten", "done", note)
        if preview and (note.startswith("perspective") or cut_words(crop)):
            preview("straighten", image)
    else:
        report("straighten", "skipped", "off")
    return image, note
