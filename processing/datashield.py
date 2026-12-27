"""Web-optimised JPEG export.

    export_image(image, source_path, output_path)

Steps: convert to sRGB -> shrink to a max long edge -> 8-bit -> JPEG encode ->
copy EXIF from the source frame with ExifTool.

Encoder, best available first (none is a hard dependency):
    1. MozJPEG `cjpeg` on PATH           (real MozJPEG encoder)
    2. cv2 + mozjpeg_lossless_optimization (cv2 output, losslessly re-optimised)
    3. cv2                                (progressive, optimised Huffman, 4:2:0)

Metadata: ExifTool copies a short list of camera details (ALLOWED_TAGS) from the source
(RAW files work). Nothing else is copied, because location can hide in many fields and
property coordinates are the address. The result is then checked without ExifTool too.
The source ICC profile is not copied: pixels are sRGB after export, and an
untagged JPEG is treated as sRGB by browsers. Orientation is reset because the
pixels are already upright. If ExifTool is missing, the JPEG is still written
without metadata and a warning is logged.

ExifTool on Windows can't open paths with characters outside the system's code page
(Urdu, for example). For those it works on copies in a plain-ASCII folder.

CLI:
    python -m processing.datashield in.tif out.jpg --source IMG_0001.CR2 [--keep-gps]
"""

import argparse
import logging
import os
import shutil
import subprocess
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.image_io import writing

log = logging.getLogger(__name__)

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)      # Windows: no black console window for each helper program

DEFAULT_MAX_LONG_EDGE = 2048
DEFAULT_QUALITY = 85
MIN_QUALITY = 40

# Only these camera details are copied. A list of what is allowed is safer than a list of what is
# removed: location can hide in many places (EXIF GPS, XMP, IPTC city and street, Photoshop
# fields, maker notes, captions), and each camera or editor adds its own.
ALLOWED_TAGS = ["Make", "Model", "LensMake", "LensModel", "ExposureTime", "FNumber", "ISO",
                "ExposureCompensation", "ExposureProgram", "MeteringMode", "Flash", "FocalLength",
                "FocalLengthIn35mmFormat", "WhiteBalance", "DateTimeOriginal"]


@dataclass
class ExportResult:
    path: Path
    width: int
    height: int
    quality: int
    bytes: int
    encoder: str
    exif_copied: bool


# ------------------------------------------------------------------- colour

def _srgb_encode(linear):
    return np.where(linear <= 0.0031308, linear * 12.92,
                    1.055 * np.power(np.maximum(linear, 0.0031308), 1 / 2.4) - 0.055)


def _srgb_decode(encoded):
    return np.where(encoded <= 0.04045, encoded / 12.92,
                    np.power((np.maximum(encoded, 0.04045) + 0.055) / 1.055, 2.4))


def _rgb_to_xyz(primaries, white):
    """RGB->XYZ matrix from xy chromaticities of the primaries and white point."""
    xyz = np.array([[x / y, 1.0, (1 - x - y) / y] for x, y in primaries]).T
    wx, wy = white
    w = np.array([wx / wy, 1.0, (1 - wx - wy) / wy])
    return xyz * np.linalg.solve(xyz, w)


_D65 = (0.3127, 0.3290)
_SRGB_TO_XYZ = _rgb_to_xyz([(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)], _D65)
_ADOBE_TO_XYZ = _rgb_to_xyz([(0.64, 0.33), (0.21, 0.71), (0.15, 0.06)], _D65)
_ADOBE_TO_SRGB = np.linalg.solve(_SRGB_TO_XYZ, _ADOBE_TO_XYZ)
_ADOBE_GAMMA = 563 / 256


def to_float(image):
    """RGB uint8 / uint16 / float(0-1) -> float32 0-1."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected an RGB image (H, W, 3), got shape {image.shape}")
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255
    if image.dtype == np.uint16:
        return image.astype(np.float32) / 65535
    if np.issubdtype(image.dtype, np.floating):
        return image.astype(np.float32, copy=False)
    raise ValueError(f"unsupported dtype {image.dtype}; use uint8, uint16 or float 0-1")


def to_srgb(image, color_space):
    """Float RGB 0-1 in `color_space` -> float sRGB-encoded 0-1."""
    if color_space == "srgb":
        out = image
    elif color_space == "linear":
        out = _srgb_encode(np.clip(image, 0, 1))
    elif color_space == "adobe_rgb":
        linear = np.power(np.clip(image, 0, 1), _ADOBE_GAMMA)
        # Adobe RGB is wider than sRGB; out-of-gamut colours are clipped.
        out = _srgb_encode(np.clip(linear @ _ADOBE_TO_SRGB.T, 0, 1))
    else:
        raise ValueError(f"unknown color_space {color_space!r}; use srgb, linear or adobe_rgb")
    return np.clip(out, 0, 1).astype(np.float32, copy=False)


def resize_long_edge(image, max_long_edge):
    """Shrink so the long edge is at most max_long_edge. Never enlarges."""
    h, w = image.shape[:2]
    scale = max_long_edge / max(h, w)
    if scale >= 1:
        return image
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------------ encoding

def _encode_cv2(rgb8, quality):
    params = [cv2.IMWRITE_JPEG_QUALITY, quality,
              cv2.IMWRITE_JPEG_OPTIMIZE, 1,
              cv2.IMWRITE_JPEG_PROGRESSIVE, 1,
              cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420]
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR), params)
    if not ok:
        raise RuntimeError("cv2 failed to encode JPEG")
    return buf.tobytes()


def _encode_cjpeg(cjpeg, rgb8, quality):
    h, w = rgb8.shape[:2]
    ppm = f"P6\n{w} {h}\n255\n".encode() + np.ascontiguousarray(rgb8).tobytes()
    run = subprocess.run([cjpeg, "-quality", str(quality), "-optimize", "-progressive",
                          "-sample", "2x2"], input=ppm, capture_output=True, creationflags=NO_WINDOW)
    if run.returncode != 0 or not run.stdout:
        raise RuntimeError(f"cjpeg failed: {run.stderr.decode(errors='replace').strip()}")
    return run.stdout


def _make_encoder():
    """Return (name, encode(rgb8, quality) -> bytes) for the best available encoder."""
    cjpeg = shutil.which("cjpeg")
    if cjpeg:
        return "mozjpeg-cjpeg", lambda img, q: _encode_cjpeg(cjpeg, img, q)
    try:
        import mozjpeg_lossless_optimization as mlo
    except ImportError:
        return "cv2", _encode_cv2
    return "cv2+mozjpeg-lossless", lambda img, q: mlo.optimize(_encode_cv2(img, q))


def encode_jpeg(rgb8, quality=DEFAULT_QUALITY, max_bytes=None):
    """Encode RGB uint8 to JPEG bytes. Returns (bytes, quality used, encoder name).

    With max_bytes, binary-search the highest quality in [MIN_QUALITY, quality]
    that fits; if even MIN_QUALITY is too big, return that and log a warning.
    """
    name, encode = _make_encoder()
    data = encode(rgb8, quality)
    if max_bytes is None or len(data) <= max_bytes:
        return data, quality, name

    lo, hi, best = MIN_QUALITY, quality - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = encode(rgb8, mid)
        if len(candidate) <= max_bytes:
            best, lo = (candidate, mid), mid + 1
        else:
            hi = mid - 1
    if best is None:
        log.warning("cannot fit %d bytes even at quality %d; using it anyway",
                    max_bytes, MIN_QUALITY)
        best = (encode(rgb8, MIN_QUALITY), MIN_QUALITY)
    return best[0], best[1], name


# ------------------------------------------------------------------ metadata

_warned_no_exiftool = False


def _temp_roots():
    """Folders to try for ExifTool's working copies. The second is for a Windows user name that
    isn't ASCII: any user may create a folder at the drive root, without admin rights."""
    return [Path(tempfile.gettempdir()), Path(os.environ.get("SystemDrive", "C:") + "/EstateLensTmp")]


@contextmanager
def _ascii_folder():
    """A new, empty folder with a plain-ASCII path, deleted afterwards; None if there is nowhere to make one."""
    for root in _temp_roots():
        work = root / f"estatelens_{uuid.uuid4().hex}"
        if not str(work).isascii():
            continue
        try:
            work.mkdir(parents=True)
            (work / "test").write_bytes(b"test")
        except OSError:
            shutil.rmtree(work, ignore_errors=True)
            continue
        break
    else:
        yield None
        return
    try:
        yield work
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if root.name == "EstateLensTmp":
            try:
                root.rmdir()             # ours; stays if another export is using it
            except OSError:
                pass


def copy_metadata(source_path, jpeg_path, width, height, keep_gps=False):
    """Copy metadata from source_path into jpeg_path in place. Returns True on success.

    Never raises for a metadata problem: the photo matters more than its camera details.
    """
    try:
        if str(source_path).isascii() and str(jpeg_path).isascii():
            return _copy_metadata(source_path, jpeg_path, width, height, keep_gps)
        if shutil.which("exiftool") is None or not Path(source_path).exists():
            return _copy_metadata(source_path, jpeg_path, width, height, keep_gps)   # logs why not
        with _ascii_folder() as work:
            if work is None:
                log.warning("no plain-ASCII folder for ExifTool; exporting without metadata")
                return False
            suffix = Path(source_path).suffix
            source = work / f"source{suffix if suffix.isascii() else ''}"
            jpeg = work / "web.jpg"
            shutil.copyfile(source_path, source)
            shutil.copyfile(jpeg_path, jpeg)
            copied = _copy_metadata(source, jpeg, width, height, keep_gps)
            if copied:
                shutil.copyfile(jpeg, jpeg_path)
            return copied
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        log.warning("metadata could not be copied (%s); exporting without it", e)
        return False


def _copy_metadata(source_path, jpeg_path, width, height, keep_gps):
    global _warned_no_exiftool
    exiftool = shutil.which("exiftool")
    if exiftool is None:
        if not _warned_no_exiftool:
            log.warning("ExifTool not found on PATH; exporting without metadata")
            _warned_no_exiftool = True
        return False
    if not Path(source_path).exists():
        log.warning("source %s not found; exporting without metadata", source_path)
        return False

    cmd = [exiftool, "-m", "-q", "-q", "-overwrite_original",
           "-all=", "-TagsFromFile", str(source_path),
           *(f"-EXIF:{tag}" for tag in ALLOWED_TAGS),
           *(["-GPS:all"] if keep_gps else []),
           "-Orientation#=1", "-ColorSpace#=1",
           f"-ExifImageWidth={width}", f"-ExifImageHeight={height}",
           str(jpeg_path)]
    run = subprocess.run(cmd, capture_output=True, text=True, errors="replace", creationflags=NO_WINDOW)
    if run.returncode != 0:
        log.warning("ExifTool failed (%s); exporting without metadata", run.stderr.strip())
        _strip_all(exiftool, jpeg_path)
        return False

    # Fail safe: a location leak is worse than losing metadata.
    if not keep_gps and (location_data(jpeg_path) or _gps_tags(exiftool, jpeg_path)):
        log.warning("Location data still present after stripping; removing all metadata")
        _strip_all(exiftool, jpeg_path)
        return False
    return True


def _gps_tags(exiftool, path):
    run = subprocess.run([exiftool, "-q", "-q", "-a", "-s", "-G1", "-GPS:all", "-XMP:all",
                          "-IPTC:all", "-Photoshop:all", str(path)],
                         capture_output=True, text=True, errors="replace", creationflags=NO_WINDOW)
    return run.stdout.strip().splitlines()


def location_data(path):
    """Places in a JPEG that hold, or could hold, location: read directly, without ExifTool.

    Returns e.g. ["EXIF GPS", "XMP"]; [] means there is none. XMP, IPTC/Photoshop, comments and unknown
    application segments are reported whatever they contain: an export needs none of them.
    """
    data = Path(path).read_bytes()
    if data[:2] != b"\xff\xd8":
        raise ValueError(f"not a JPEG: {path}")
    found, i = [], 2
    while i + 4 <= len(data) and data[i] == 0xFF:
        marker = data[i + 1]
        if marker == 0xFF:                       # fill byte
            i += 1
            continue
        if marker in (0xDA, 0xD9):               # image data / end
            break
        size = int.from_bytes(data[i + 2:i + 4], "big")
        body = data[i + 4:i + 2 + size]
        if marker == 0xE1 and body.startswith(b"Exif\0\0"):
            if _exif_has_gps(body[6:]):
                found.append("EXIF GPS")
        elif marker == 0xE1:
            found.append("XMP")
        elif marker == 0xED:
            found.append("IPTC/Photoshop")
        elif marker == 0xFE:
            found.append("comment")
        elif 0xE2 <= marker <= 0xEF and not (marker == 0xEE and body.startswith(b"Adobe")):
            found.append(f"APP{marker - 0xE0}")
        i += 2 + size
    if b"\xff\xd9" in data and data[data.rfind(b"\xff\xd9") + 2:].strip(b"\0"):
        found.append("data after the image")
    return found


def _exif_has_gps(tiff):
    """True if the main image directory points to a GPS directory (tag 0x8825), or can't be read."""
    try:
        order = {b"II": "little", b"MM": "big"}[tiff[:2]]
        number = lambda at, n: int.from_bytes(tiff[at:at + n], order)
        start = number(4, 4)
        if start + 2 > len(tiff):
            return True
        return any(number(start + 2 + 12 * k, 2) == 0x8825 for k in range(number(start, 2)))
    except (KeyError, IndexError):
        return True                              # unreadable: assume the worst


def _strip_all(exiftool, path):
    subprocess.run([exiftool, "-q", "-q", "-m", "-overwrite_original", "-all=", str(path)],
                   capture_output=True, creationflags=NO_WINDOW)


# -------------------------------------------------------------------- export

def export_image(image, source_path, output_path, max_long_edge=DEFAULT_MAX_LONG_EDGE,
                 quality=DEFAULT_QUALITY, max_bytes=None, color_space="srgb",
                 keep_gps=False):
    """Export an RGB image as a web-ready JPEG with metadata from source_path.

    image: RGB array, uint8 / uint16 / float 0-1, in `color_space`
           ("srgb" for rawpy's default output, "linear", or "adobe_rgb").
    source_path: original frame (RAW or JPEG) to copy metadata from.
    """
    if max_long_edge < 1:
        raise ValueError("max_long_edge must be positive")
    if not 1 <= quality <= 100:
        raise ValueError("quality must be 1-100")
    output_path = Path(output_path)

    rgb = to_srgb(resize_long_edge(to_float(image), max_long_edge), color_space)
    rgb8 = (rgb * 255 + 0.5).astype(np.uint8)
    h, w = rgb8.shape[:2]
    data, used_quality, encoder = encode_jpeg(rgb8, quality, max_bytes)

    # Write to a temp file beside the output and rename into place, so a crash
    # never leaves a half-written JPEG under the real name.
    # Not mkstemp(): on Windows it retries for ages in a folder that refuses new files.
    tmp = output_path.parent / f"tmp{uuid.uuid4().hex}.jpg"
    try:
        with writing(output_path):
            output_path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(data)
        exif_copied = copy_metadata(source_path, tmp, w, h, keep_gps)
        # Last line of defence: nothing carrying location leaves here. Without copied metadata the
        # file is written again below from the encoder's own bytes, which never have any.
        if exif_copied and not keep_gps and location_data(tmp):
            log.warning("location data still present; exporting without any metadata")
            exif_copied = False
        with writing(output_path):
            if not exif_copied:          # also undoes a metadata copy that broke off halfway
                tmp.write_bytes(data)
            os.replace(tmp, output_path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:                  # the drive is gone: keep the error that says so
            pass

    return ExportResult(output_path, w, h, used_quality, output_path.stat().st_size,
                        encoder, exif_copied)


# ------------------------------------------------------------ pipeline step

WEB_DIR = "web"


def web_path(out_path):
    """Where the web copy of a pipeline output goes: <output folder>/web/<name>_web.jpg."""
    out_path = Path(out_path)
    return out_path.parent / WEB_DIR / f"{out_path.stem}_web.jpg"


def web_step(rgb, source_path, out_path, max_long_edge=DEFAULT_MAX_LONG_EDGE, quality=DEFAULT_QUALITY,
             keep_gps=False):
    """Last pipeline step: export the final RGB image as a web-ready JPEG next to `out_path`.

    `source_path` is the frame whose camera metadata is copied (GPS removed unless `keep_gps`);
    the pipeline passes the bracket's normal exposure. `max_long_edge` None keeps the full size.
    Returns the ExportResult.
    """
    return export_image(rgb, source_path, web_path(out_path), max_long_edge or max(rgb.shape[:2]), quality,
                        keep_gps=keep_gps)


def remove_web(out_path):
    """When web export is switched off, drop a web copy left by an earlier run."""
    web_path(out_path).unlink(missing_ok=True)


def web_note(result):
    """A few words for a list row or log line."""
    if result.exif_copied:
        return f"web {result.width}x{result.height}, camera details copied, no location data"
    return f"web {result.width}x{result.height}, no metadata (ExifTool not found or failed)"


def main():
    ap = argparse.ArgumentParser(description="Web-optimised JPEG export")
    ap.add_argument("input", type=Path, help="image to export (TIFF, PNG, JPEG)")
    ap.add_argument("output", type=Path)
    ap.add_argument("--source", type=Path, help="frame to copy metadata from (default: input)")
    ap.add_argument("--max-long-edge", type=int, default=DEFAULT_MAX_LONG_EDGE)
    ap.add_argument("--quality", type=int, default=DEFAULT_QUALITY)
    ap.add_argument("--max-bytes", type=int)
    ap.add_argument("--color-space", choices=["srgb", "linear", "adobe_rgb"], default="srgb")
    ap.add_argument("--keep-gps", action="store_true",
                    help="keep GPS coordinates (stripped by default: they reveal the address)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    bgr = cv2.imread(str(args.input), cv2.IMREAD_UNCHANGED)
    if bgr is None:
        ap.error(f"cannot read {args.input}")
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    rgb = cv2.cvtColor(bgr[:, :, :3], cv2.COLOR_BGR2RGB)

    r = export_image(rgb, args.source or args.input, args.output, args.max_long_edge,
                     args.quality, args.max_bytes, args.color_space, args.keep_gps)
    print(f"{r.path}: {r.width}x{r.height}, q{r.quality}, {r.bytes / 1024:.0f} KB, "
          f"{r.encoder}, exif {'copied' if r.exif_copied else 'not copied'}")


if __name__ == "__main__":
    main()
