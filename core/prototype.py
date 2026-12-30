"""Throwaway end-to-end prototype: RAW brackets -> Mertens fusion -> JPEGs.

Replaced by processing/chromaraw.py and processing/lumamerge.py once Hadeed
writes them. Do not build on this file.

Usage:
    python -m core.prototype <input_dir> <output_dir> [--half-size] [--no-align] [--dry-run]
                             [--no-perspective] [--clahe-clip 1.5] [--saturation 1.1]
"""

import argparse
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import exifread
import numpy as np
import rawpy

from core.image_io import RAW_EXTS, file_type, imread_any, write_image
from core.truevertical import crop_photo, cut_words, line_picture, straighten
from processing import lumamerge

TIFF_EXTS = {".tif", ".tiff"}  # synthetic test brackets; rawpy cannot read these
JPEG_EXTS = {".jpg", ".jpeg"}  # already-developed frames; read with OpenCV, not rawpy
UNSUPPORTED_EXTS = {".cr3", ".raf", ".rw2", ".heic"}   # camera photos EstateLens can't use yet
# Endings of the JPEGs EstateLens writes itself. They are results, never source frames.
OWN_OUTPUT_ENDINGS = ("_fused", "_web", "_nosky", "_untoned", "_light")
BRACKET_SIZE = 3
# Frames this close together belong to one bracket. Commercial HDR systems allow
# up to 90s; 3s used to split tripod brackets shot at a slower pace.
GAP_SECONDS = 30.0
# Once a bracket has at least three frames, a shorter pause starts a new one.
# This separates back-to-back five-shot sequences without splitting a long
# exposure that is still completing a three-shot bracket.
BETWEEN_BRACKETS_GAP_SECONDS = 10.0
SET_STEP_EV = 1.0      # between the shots of an HDR set, where only this tells it from separate photos
JPEG_QUALITY = 95
CLAHE_CLIP = 1.5
CLAHE_TILES = (8, 8)
SATURATION = 1.1


def read_exif(path, group="EXIF", time_tag="DateTimeOriginal"):
    """Return (timestamp, exposure_time, f_number, iso); missing values are None.

    `group` is the part of the file to read the tags from, as exifread names it.
    """
    with open(path, "rb") as f:
        tags = exifread.process_file(f, details=False)

    def number(key):
        tag = tags.get(key)
        return float(tag.values[0]) if tag else None

    stamp = tags.get(f"{group} {time_tag}")
    try:
        timestamp = datetime.strptime(str(stamp), "%Y:%m:%d %H:%M:%S") if stamp else None
    except ValueError:
        timestamp = None
    return (timestamp, number(f"{group} ExposureTime"), number(f"{group} FNumber"),
            number(f"{group} ISOSpeedRatings"))


FULL_FRAME_DIAGONAL_MM = 43.267   # 36 x 24 mm film: what "35 mm equivalent" focal lengths refer to


def read_focal_35mm(path):
    """35 mm-equivalent focal length from EXIF (FocalLengthIn35mmFilm), or None if missing or implausible."""
    try:
        with open(path, "rb") as f:
            tag = exifread.process_file(f, details=False).get("EXIF FocalLengthIn35mmFilm")
        value = float(tag.values[0]) if tag else None
    except (OSError, ValueError, TypeError, IndexError, ZeroDivisionError):
        return None
    return value if value and 8 <= value <= 600 else None


WIDEST_SENSOR_ASPECT = 1.55      # 3:2 plus a little; frames wider than this are crops of the sensor
CROPPED_FRAME_SENSOR_ASPECT = 4 / 3


def focal_px(focal_35mm, width, height):
    """Focal length in pixels of a frame decoded at width x height (before any crop).

    "35 mm equivalent" means: the same angle of view across the sensor's diagonal as across
    36 x 24 mm film. A frame up to 3:2 is the whole sensor, so its own diagonal is used. A wider
    frame (16:9) is cut from the sensor keeping its long side; such sensors are 4:3 (phones,
    compacts), so the sensor diagonal is 1.25 x the long side. Cropping after decoding keeps the
    focal length in pixels; scaling (half size) is already in width and height.
    """
    if not focal_35mm:
        return None
    long_side, short_side = max(width, height), min(width, height)
    if long_side / short_side > WIDEST_SENSOR_ASPECT:
        short_side = long_side / CROPPED_FRAME_SENSOR_ASPECT
    return focal_35mm / FULL_FRAME_DIAGONAL_MM * float(np.hypot(long_side, short_side))


def read_bias(path):
    """EXIF exposure compensation in EV (e.g. 0, -2, +2 in an auto bracket), or None.

    Auto-bracketing gives every frame of one bracket a different value and starts
    again for the next bracket, which is how back-to-back brackets are told apart.
    """
    try:
        with open(path, "rb") as f:
            tags = exifread.process_file(f, details=False)
        tag = tags.get("EXIF ExposureBiasValue")
        return float(tag.values[0]) if tag else None
    except Exception:  # unreadable or empty file: no bias, grouping falls back to other rules
        return None


def read_shot(path):
    """What identifies the shot and the lens: (exact time or None, lens or None).

    The exact time includes sub-seconds, so a RAW and the JPEG saved with it can be
    paired whatever their names are. Phones switch lens by themselves, even within a bracket.
    """
    try:
        with open(path, "rb") as f:
            tags = exifread.process_file(f, details=False)
    except Exception:
        return None, None
    stamp, sub = tags.get("EXIF DateTimeOriginal"), tags.get("EXIF SubSecTimeOriginal")
    exact = f"{stamp}.{str(sub).strip()}" if stamp and sub and str(sub).strip() else None
    # Focal length is left out: a zoom lens reports a slightly different value as it focuses.
    lens = tags.get("EXIF LensModel")
    return exact, (str(lens).strip() or None) if lens else None


def pair_stem(path):
    """Name shared by the files of one shot: 'PXL_1.RAW-01.jpg' and 'PXL_1.RAW-02.ORIGINAL.dng' -> 'pxl_1'.

    Sharing apps sometimes add a second ending, so 'IMG_1.jpg.jpeg' -> 'img_1' too.
    """
    return re.sub(r"(\.raw-\d+(\.[a-z]+)*|(\.jpe?g)+)$", "", path.stem.casefold())


def is_pair(bracket):
    """True for one shot saved twice: its RAW and the JPEG the phone made of it (frames or paths)."""
    paths = [Path(f["path"] if isinstance(f, dict) else f) for f in bracket]
    return (len(paths) == 2 and pair_stem(paths[0]) == pair_stem(paths[1])
            and sorted((file_type(p) in RAW_EXTS) + 2 * (file_type(p) in JPEG_EXTS) for p in paths) == [1, 2])


def describe_exposure(frame, bracket=None):
    """Shutter speed, plus aperture and ISO when they vary across `bracket`.

    Without a bracket only the shutter is shown, as before. With one, a bracket
    shot by changing ISO or aperture no longer reads as "1/60 1/60 1/60".
    """
    t = frame["exposure"]
    parts = ["?" if t is None else f"1/{round(1 / t)}" if t < 1 else f"{t:g}s"]
    if bracket is not None:
        if len({f["f_number"] for f in bracket}) > 1:
            n = frame["f_number"]
            parts.append("f/?" if n is None else f"f/{n:g}")
        if len({f["iso"] for f in bracket}) > 1:
            iso = frame["iso"]
            parts.append("ISO?" if iso is None else f"ISO{iso:g}")
    return " ".join(parts)


def brightness(frame):
    """Relative exposure: shutter * ISO / aperture^2. None if any value is missing."""
    if None in (frame["exposure"], frame["f_number"], frame["iso"]):
        return None
    return frame["exposure"] * frame["iso"] / frame["f_number"] ** 2


def exposure_order(frame):
    """Sort key: dark to bright, then filename when exposures are genuinely identical."""
    return brightness(frame), frame["path"].name.casefold()      # of a pair, the .dng before the .jpg


def is_own_output(path):
    """True for a JPEG named like one EstateLens wrote (*_fused.jpg, *_nosky.jpg...)."""
    return path.suffix.lower() in JPEG_EXTS and path.stem.lower().endswith(OWN_OUTPUT_ENDINGS)


def jpeg_is_truncated(data):
    """True if JPEG bytes stop before the picture's end marker.

    OpenCV decodes a cut-off JPEG without an error (it fills the lost rows with grey). The
    marker is looked for after the picture data starts, so the one inside an embedded
    thumbnail doesn't count, and phones may store more data (a video, a gain map) after it.
    """
    i = 2
    while i + 4 <= len(data) and data[i] == 0xFF:
        if data[i + 1] == 0xFF:              # fill byte
            i += 1
        elif data[i + 1] == 0xDA:            # the picture data starts
            return data.find(b"\xff\xd9", i) < 0
        else:
            i += 2 + int.from_bytes(data[i + 2:i + 4], "big")
    return True


def damage(path):
    """Why a photo can't be used ("can't be read" or "is cut off"), or None if it is sound.

    Cheap next to a full decode: a RAW is unpacked but not developed, and a JPEG is
    decoded at 1/8 size, which still reads all of its data.
    """
    suffix = file_type(path)
    try:
        if suffix in RAW_EXTS:
            with rawpy.imread(str(path)) as raw:
                raw.unpack()
            return None
        if suffix in JPEG_EXTS:
            data = path.read_bytes()
            if data[:2] == b"\xff\xd8" and jpeg_is_truncated(data):
                return "is cut off"
        flags = cv2.IMREAD_REDUCED_GRAYSCALE_8 if suffix in JPEG_EXTS else cv2.IMREAD_UNCHANGED
        return None if imread_any(path, flags) is not None else "can't be read"
    except Exception:
        return "can't be read"


def _sound_frame(path, lens):
    timestamp, exposure, f_number, iso = read_exif(path)
    return {"path": path, "timestamp": timestamp, "exposure": exposure, "f_number": f_number, "iso": iso,
            "bias": read_bias(path), "lens": lens, "damage": None}


def find_frames(folder, progress=None, found=None):
    """The photos in `folder`. A damaged one has "damage" set and no EXIF; group_brackets() leaves it out.

    `progress(read, total)` is called before the first photo file and after each one. It only
    watches: the result is the same without it. An exception it raises ends the search.
    A RAW without a time of its own, but with a JPEG of the same name that has one, gets "jpeg": that frame.
    A RAW with no time and no such JPEG takes them from its "Image" tags, where some phones write them.
    `found`, an empty list, is filled as the files are read, so that `progress` can look at it.
    """
    frames = [] if found is None else found
    paths = sorted(path for path in folder.iterdir() if path.is_file() and not is_own_output(path))
    raws = [path for path in paths if path.suffix.lower() in RAW_EXTS]
    raw_stems = {pair_stem(path) for path in raws}
    photos = [path for path in paths if path.suffix.lower() in RAW_EXTS | TIFF_EXTS | JPEG_EXTS]
    if progress:
        progress(0, len(photos))
    # Some phone apps write the time only into the JPEG. Its RAW then takes the time and exposure from there.
    jpegs = {pair_stem(path): path for path in photos if path.suffix.lower() in JPEG_EXTS}
    raw_times = {read_shot(path)[0] for path in raws} - {None}
    for read, path in enumerate(photos):
        if progress and read:
            progress(read, len(photos))
        # Cameras often save a JPEG alongside each RAW. Treating both as
        # exposures duplicates frames and changes the bracket boundaries.
        if path.suffix.lower() in JPEG_EXTS and pair_stem(path) in raw_stems:
            continue
        exact, lens = read_shot(path)
        if path.suffix.lower() in JPEG_EXTS and exact in raw_times:
            continue
        problem = damage(path)
        if problem:
            frames.append({"path": path, "timestamp": None, "exposure": None, "f_number": None,
                           "iso": None, "bias": None, "lens": None, "damage": problem})
            continue
        frame = _sound_frame(path, lens)
        twin = jpegs.get(pair_stem(path)) if path in raws and frame["timestamp"] is None else None
        if twin is not None and file_type(path) in RAW_EXTS and not damage(twin):
            jpeg = _sound_frame(twin, read_shot(twin)[1])
            if jpeg["timestamp"] is not None:
                frame = {**jpeg, "path": path, "jpeg": jpeg}
        elif twin is None and frame["timestamp"] is None and file_type(path) in RAW_EXTS:
            # Only for a RAW: in a JPEG or TIFF, Image DateTime can be the date of an edit.
            values = zip(("timestamp", "exposure", "f_number", "iso"), read_exif(path, "Image", "DateTime"))
            frame.update({key: value for key, value in values if frame[key] is None})
        frames.append(frame)
    if progress:
        progress(len(photos), len(photos))
    return frames


def unsupported_warning(folder):
    """"3 files skipped: format not supported yet (.cr3)", or None if there are no such files."""
    found = [p.suffix.lower() for p in folder.iterdir() if p.suffix.lower() in UNSUPPORTED_EXTS and p.is_file()]
    if not found:
        return None
    return (f"{len(found)} file{'' if len(found) == 1 else 's'} skipped: format not supported yet "
            f"({', '.join(sorted(set(found)))})")


def chunk(cluster, warnings, size=BRACKET_SIZE):
    """Split a cluster into full brackets of `size`; keep a lone trailing photo.

    A damaged frame keeps its place in the count, so the brackets after it don't shift. Its own
    bracket is kept without it if at least BRACKET_SIZE frames remain.
    """
    if any(f.get("damage") for f in cluster):
        brackets = []
        for i in range(0, len(cluster), size):
            part = cluster[i:i + size]
            good = [f for f in part if not f.get("damage")]
            if len(part) == 1 and good:
                brackets.append(good)
            elif len(part) == size and (len(good) == size or len(good) >= BRACKET_SIZE):
                brackets.append(good)
            elif good:
                names = ", ".join(f["path"].name for f in good)
                warnings.append(f"incomplete bracket skipped ({len(good)} of {size}): {names}")
        return brackets
    full = len(cluster) - len(cluster) % size
    leftover = cluster[full:]
    brackets = [cluster[i:i + size] for i in range(0, full, size)]
    if len(leftover) == 1:
        brackets.append(leftover)
    elif leftover:
        names = ", ".join(f["path"].name for f in leftover)
        warnings.append(f"incomplete bracket skipped ({len(leftover)} of {size}): {names}")
    return brackets


JPEG_ONLY_WARNING = "⚠ JPEG only: less detail than RAW"


def is_jpeg_only(bracket):
    """True if every frame is a JPEG: it still works, but windows and shadows have less to recover."""
    return bool(bracket) and all(file_type(f["path"]) in JPEG_EXTS for f in bracket)


def _repeats_exposure(frame, cluster):
    """True if `frame` repeats an exposure already in `cluster`: the camera began a new bracket.

    Within one bracket no exposure repeats. Exposure compensation (bias) is the best
    signal, because auto-bracketing restarts its pattern (0, -2, +2, 0, -2, +2...) even
    when the camera re-meters a new room. It is used when every frame has it and the
    cluster's values vary (manual bracketing leaves them all at 0). Otherwise the
    exposure settings themselves (shutter, aperture, ISO) are compared.
    """
    bias = frame.get("bias")
    biases = [f.get("bias") for f in cluster]
    if bias is not None and None not in biases and len(set(biases)) > 1:
        return bias in biases
    key = (frame.get("exposure"), frame.get("f_number"), frame.get("iso"))
    if key[0] is None:
        return False
    return key in {(f.get("exposure"), f.get("f_number"), f.get("iso")) for f in cluster}


DAMAGED_FILE = "Damaged photo left out: "
NO_EXIF_WARNING = "some files have no EXIF timestamp; grouping by filename order"


SAME_EXPOSURE_EV = 0.5        # brackets step by at least 2/3 EV: closer than this is a repeat


def one_lens(bracket):
    """(frames that share the bracket's most common lens, frames from other lenses).

    Photos from two lenses show different views and can't be merged. If EXIF has no lens, or
    no lens has at least two frames, nothing is separated.
    """
    lenses = [f.get("lens") for f in bracket]
    if None in lenses or len(set(lenses)) == 1:
        return list(bracket), []
    common = max(dict.fromkeys(lenses), key=lenses.count)
    if lenses.count(common) < 2:
        return list(bracket), []
    return ([f for f in bracket if f["lens"] == common], [f for f in bracket if f["lens"] != common])


def bracket_warnings(bracket):
    """Problems with how a bracket was shot that are worth telling the user about."""
    warnings = []
    if is_pair(bracket):
        return warnings                     # one shot, so of course the exposure is the same
    kept, others = one_lens(bracket)
    if others:
        warnings.append(f"⚠ {len(others)} exposure{'' if len(others) == 1 else 's'} left out: taken with another lens")
    levels = sorted(np.log2(b) for b in map(brightness, kept) if b)
    if len(levels) == len(kept) and any(b - a < SAME_EXPOSURE_EV for a, b in zip(levels, levels[1:])):
        warnings.append("⚠ repeated exposure in this bracket")
    return warnings


def exposure_gap(bracket):
    """(darkest frame, brightest frame, their brightness ratio) if a RAW bracket has a repeated exposure
    where its middle one should be, and too big a gap for the merge; otherwise None.

    Merging those leaves a flat grey patch wherever the bright frames are pure white and the dark
    one is nearly black (a lit wall, for example).
    """
    if len(bracket) < 3 or any(file_type(f["path"]) not in RAW_EXTS or not brightness(f) for f in bracket):
        return None
    frames = sorted(bracket, key=brightness)
    levels = [float(np.log2(brightness(f))) for f in frames]
    steps = [b - a for a, b in zip(levels, levels[1:])]
    if max(steps) <= lumamerge.MAX_GAP_EV or sum(step >= SAME_EXPOSURE_EV for step in steps) != 1:
        return None
    return frames[0], frames[-1], brightness(frames[-1]) / brightness(frames[0])


def has_timestamps(frames):
    """False if any frame lacks an EXIF timestamp, so bracket boundaries can't be found by time."""
    return all(f["timestamp"] is not None for f in frames)


def _pairs_and_sets(frames):
    """Brackets from RAWs whose time comes from their JPEG (see find_frames).

    Shots taken one after another are one HDR set only if each is at least SET_STEP_EV brighter than the one
    before; else they are separate photos, and each is merged from its own RAW and JPEG.
    """
    plain = [{key: value for key, value in f.items() if key != "jpeg"} for f in frames]
    jpegs = {f["path"]: f["jpeg"] for f in frames}
    brackets, used = [], set()
    for bracket in group_brackets(plain)[0]:
        levels = sorted(np.log2(b) for b in map(brightness, bracket) if b)
        if len(bracket) >= BRACKET_SIZE and len(levels) == len(bracket) and min(np.diff(levels)) >= SET_STEP_EV:
            brackets.append(bracket)
            used |= {f["path"] for f in bracket}
    return brackets + [[f, jpegs[f["path"]]] for f in plain if f["path"] not in used]


def group_brackets(frames, frames_per_bracket=BRACKET_SIZE):
    """Group by capture time; keep singles and sets of at least three.

    Without timestamps nothing in the files marks where one bracket ends, so frames
    are taken in filename order in sets of `frames_per_bracket`, which the user
    supplies (the app asks only for such folders; default 3).

    Damaged frames (see find_frames) are reported first and never put in a bracket.
    """
    everything = frames
    warnings = [f"{DAMAGED_FILE}{f['path'].name} {f['damage']}" for f in frames if f.get("damage")]
    frames = [f for f in frames if not f.get("damage")]
    if not frames:
        return [], warnings
    if any(f.get("jpeg") for f in frames):
        others, more = group_brackets([f for f in frames if not f.get("jpeg")], frames_per_bracket)
        brackets = _pairs_and_sets([f for f in frames if f.get("jpeg")]) + others
        if has_timestamps(frames):
            brackets.sort(key=lambda b: (b[0]["timestamp"], b[0]["path"].name))
        return brackets, warnings + more
    if not has_timestamps(frames):
        if frames_per_bracket < 2:
            raise ValueError("frames_per_bracket must be at least 2")
        warnings.append(f"{NO_EXIF_WARNING}, {frames_per_bracket} frames per bracket")
        return chunk(sorted(everything, key=lambda f: f["path"].name), warnings, frames_per_bracket), warnings

    frames = sorted(frames, key=lambda f: (f["timestamp"], f["path"].name))
    clusters = [[frames[0]]]
    for prev, cur in zip(frames, frames[1:]):
        # Timestamps mark the start of an exposure, so measure from the end of the previous one.
        prev_end = prev["timestamp"].timestamp() + (prev["exposure"] or 0)
        gap = cur["timestamp"].timestamp() - prev_end
        full = len(clusters[-1]) >= BRACKET_SIZE
        if gap <= GAP_SECONDS and not (
            full and (gap > BETWEEN_BRACKETS_GAP_SECONDS or _repeats_exposure(cur, clusters[-1]))
        ):
            clusters[-1].append(cur)
        else:
            clusters.append([cur])

    brackets = []
    for cluster in clusters:
        if len(cluster) == 1 or len(cluster) >= BRACKET_SIZE:
            brackets.append(cluster)
        else:
            names = ", ".join(f["path"].name for f in cluster)
            warnings.append(f"incomplete bracket skipped ({len(cluster)} of at least {BRACKET_SIZE}): {names}")
    return brackets, warnings


def load_image(path, half_size):
    """Return an RGB float32 image scaled to 0-255, the range MergeMertens expects."""
    if file_type(path) in TIFF_EXTS | JPEG_EXTS:
        # IMREAD_COLOR turns a JPEG the way its EXIF says, as LibRaw does with a RAW.
        img = imread_any(path, cv2.IMREAD_COLOR if file_type(path) in JPEG_EXTS else cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError("OpenCV could not read the file")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if half_size:
            img = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    else:
        with rawpy.imread(str(path)) as raw:
            # no_auto_bright keeps the exposure differences between frames;
            # camera white balance keeps colour consistent across the bracket.
            img = raw.postprocess(no_auto_bright=True, use_camera_wb=True,
                                  output_bps=16, half_size=half_size)
    scale = 255.0 / np.iinfo(img.dtype).max
    return img.astype(np.float32) * scale


def align(images):
    """Line every frame up with the middle exposure (LumaMerge); cropped to the area all frames cover."""
    return lumamerge.align_frames(images).images


def _report(progress, step, status, note=""):
    """Tell an optional listener which step is running. `progress` is None outside the app."""
    if progress is not None:
        progress(step, status, note)


def prepare_frames(bracket, half_size, do_align, warnings=None, progress=None, info=None):
    """Decode, line up and de-ghost one bracket. Shared by the app and the batch tool.

    Frames shot with another lens are left out. `warnings`, a list, receives text for the user.
    `progress`, if given, is called as progress(step, status, note) as each step starts and
    ends; it only reports, and the result is the same with or without it. `info`, a dict,
    receives "focal_px": the lens's focal length in pixels from EXIF, or None if unknown, and with exactly
    two exposures "pair": how many times brighter the second is, or None if unknown or not RAW.
    """
    warnings = [] if warnings is None else warnings
    warnings += bracket_warnings(bracket)
    kept, _others = one_lens(bracket)
    gap = exposure_gap(kept)
    if gap:                                 # the repeated frame adds nothing: its place goes to a made one
        kept = [f for f in kept if f is gap[0]] + [next(f for f in kept if brightness(f) == brightness(gap[1]))]
    images = []
    for n, f in enumerate(kept, 1):
        _report(progress, "read", "running", f"frame {n} of {len(kept)}")
        images.append(load_image(f["path"], half_size))
    if len({img.shape for img in images}) != 1:
        raise ValueError("frames have different sizes (from different cameras, lenses or zoom settings)")
    height, width = images[0].shape[:2]
    if info is not None:
        info["focal_px"] = focal_px(read_focal_35mm(kept[0]["path"]), width, height)
        if len(kept) == 2 and not gap:
            raw = all(file_type(f["path"]) in RAW_EXTS and brightness(f) for f in kept)
            info["pair"] = brightness(kept[1]) / brightness(kept[0]) if raw else None
    _report(progress, "read", "done", f"{len(images)} frames, {width}×{height}")
    if do_align:
        _report(progress, "align", "running")
        result = lumamerge.align_frames(images)
        images = result.images
        if result.note:
            warnings.append(result.note)
        _report(progress, "align", "done", result.note or "frames line up")
    else:
        _report(progress, "align", "skipped", "off")
    if gap:
        images.insert(1, lumamerge.middle_exposure(images[0], gap[2]))
    if lumamerge.DEGHOST and len(images) > 1 and not is_pair(kept):    # nothing moves within one shot
        _report(progress, "merge", "running", "checking for movement")
        ghosts = lumamerge.remove_ghosts(images, made=gap is not None)
        images = ghosts.images
        if ghosts.note:
            warnings.append(ghosts.note)
        fixed = sum(f > 0 for f in ghosts.fractions)
        _report(progress, "merge", "running",
                f"movement fixed in {fixed} of {len(images)} frames" if fixed else "nothing moved")
    return images


def enhance(img, clahe_clip=CLAHE_CLIP, saturation=SATURATION):
    """Local contrast (CLAHE on L in LAB), then saturation boost (S in HSV).

    Takes and returns 8-bit RGB. clahe_clip=0 or saturation=1.0 skips that step.
    """
    if clahe_clip > 0:
        # Only lightness is equalised, so colours don't shift. Must be 8-bit:
        # CLAHE rejects float, and OpenCV's LAB conversion has no 16-bit mode.
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=CLAHE_TILES)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if saturation != 1.0:
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        # Multiply in float: in uint8, 220 * 1.25 would wrap around to 19.
        s = hsv[:, :, 1].astype(np.float32) * saturation
        hsv[:, :, 1] = np.clip(s, 0, 255).astype(np.uint8)
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return img


def merge_exposures(images, info, merge):
    """`merge(images)`, except for the exactly two exposures `info` (from prepare_frames) says are left."""
    if len(images) == 2 and "pair" in info:
        return lumamerge.merge_two(images, info["pair"], merge)
    return merge(images)


def fuse_to_image(bracket, half_size, do_align, do_perspective=True, warnings=None, progress=None, preview=None,
                  *, angle=None, info=None, crop=None):
    """Decode, align, fuse and straighten one bracket, before any post-processing.

    Returns (RGB uint8 image, note about the perspective step or None). The image is
    what enhance_and_save() takes, so callers can keep it and re-apply contrast and
    saturation without fusing again. `progress` is as in prepare_frames(). `preview`, if given, is called
    as preview(step, image) after the merge and after a straightening; it must not change the image.
    `angle` straightens by that many degrees instead of automatically; `info`, a dict, gets the "turn".
    `crop`, {"left": percent, ...}, is cut off right after that, also when nothing is straightened.
    """
    info = {} if info is None else info
    do_perspective = do_perspective or angle is not None
    images = prepare_frames(bracket, half_size, do_align, warnings, progress, info)
    _report(progress, "merge", "running", f"{len(images)} exposures")
    lines_from = line_picture(images) if do_perspective else None
    fused = merge_exposures(images, info, cv2.createMergeMertens().process)
    out = np.clip(fused * 255, 0, 255).astype(np.uint8)
    _report(progress, "merge", "done", f"{len(images)} exposures merged")
    if preview:
        preview("merge", out)
    note = None
    if do_perspective or cut_words(crop):
        _report(progress, "straighten", "running")
        # truevertical only uses the image for grayscale edge detection and a
        # channel-agnostic warp, so it is happy with RGB. It declines images it
        # cannot correct and returns them unchanged; say so instead of going quiet.
        if do_perspective:
            out, note = straighten(out, info.get("focal_px"), lines_from, angle, info)
        out, note = crop_photo(out, note, crop)
        _report(progress, "straighten", "done", note)
        if preview and (note.startswith("perspective") or cut_words(crop)):
            preview("straighten", out)
    else:
        _report(progress, "straighten", "skipped", "off")
    return out, note


def enhance_and_save(img, out_path, clahe_clip=CLAHE_CLIP, saturation=SATURATION):
    """CLAHE and saturation on a fuse_to_image() result, then write the JPEG.

    `img` is not modified. Returns the enhanced RGB image that was written.
    """
    out = enhance(img, clahe_clip, saturation)
    write_image(out_path, cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return out


def fuse_bracket(bracket, out_path, half_size, do_align, do_perspective=True,
                 clahe_clip=CLAHE_CLIP, saturation=SATURATION):
    """Fuse one bracket and write a JPEG. Returns a note about the perspective step, or None."""
    img, note = fuse_to_image(bracket, half_size, do_align, do_perspective)
    enhance_and_save(img, out_path, clahe_clip, saturation)
    return note


def main():
    parser = argparse.ArgumentParser(description="Fuse exposure brackets into JPEGs (prototype).")
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--half-size", action="store_true", help="decode at half resolution (faster, ~4x less memory)")
    parser.add_argument("--no-align", action="store_true", help="skip alignment (tripod shots)")
    parser.add_argument("--dry-run", action="store_true", help="print the groups without fusing")
    parser.add_argument("--no-perspective", action="store_true",
                        help="skip perspective correction (on by default)")
    parser.add_argument("--clahe-clip", type=float, default=CLAHE_CLIP,
                        help=f"CLAHE clip limit on lightness, 0 to disable (default {CLAHE_CLIP})")
    parser.add_argument("--saturation", type=float, default=SATURATION,
                        help=f"saturation multiplier, 1.0 to disable (default {SATURATION})")
    args = parser.parse_args()
    if args.clahe_clip < 0 or args.saturation < 0:
        parser.error("--clahe-clip and --saturation must not be negative")

    if not args.input_dir.is_dir():
        sys.exit(f"error: {args.input_dir} is not a folder")

    frames = find_frames(args.input_dir)
    if not frames:
        sys.exit(f"error: no RAW, TIFF or JPEG files in {args.input_dir}")

    brackets, warnings = group_brackets(frames)
    for w in warnings:
        print(f"WARNING: {w}")
    print(f"{len(frames)} files -> {len(brackets)} brackets")

    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    done = failed = 0
    for i, bracket in enumerate(brackets, 1):
        # Order dark to bright when EXIF allows it; otherwise keep capture/filename order.
        if all(brightness(f) is not None for f in bracket):
            bracket = sorted(bracket, key=exposure_order)
            if len({brightness(f) for f in bracket}) == 1:
                print(f"WARNING: bracket {i} has identical exposures; may not be a real bracket")

        out_path = args.output_dir / f"{bracket[0]['path'].stem}_fused.jpg"
        names = " ".join(f["path"].name for f in bracket)
        exposures = ", ".join(describe_exposure(f, bracket) for f in bracket)
        prefix = f"[{i}/{len(brackets)}] {names} | {exposures}"

        if args.dry_run:
            print(prefix)
            continue

        start = time.perf_counter()
        try:
            note = fuse_bracket(bracket, out_path, args.half_size, not args.no_align,
                                not args.no_perspective, args.clahe_clip, args.saturation)
        except Exception as e:  # prototype: report and keep going
            print(f"{prefix} -> FAILED: {e}")
            failed += 1
            continue
        suffix = f" | {note}" if note else ""
        print(f"{prefix} -> {out_path.name} ({time.perf_counter() - start:.1f}s){suffix}")
        done += 1

    if not args.dry_run:
        print(f"done: {done} fused, {failed} failed, output in {args.output_dir}")


if __name__ == "__main__":
    main()
