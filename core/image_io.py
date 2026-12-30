"""Read and write images at any path.

    imread_any(path, flags)          -> image, or None if it can't be read
    file_type(path)                  -> ".dng", ".jpg"...; what the file holds, if its name says RAW
    imwrite_any(path, image, params) -> True, or False if it can't be written
    write_image(path, image, params) -> the same, but raises WriteError saying why
    with writing(path): ...          -> any OSError inside becomes a WriteError

OpenCV's own imread and imwrite fail on Windows when a folder or file name has
characters outside the system's code page (Urdu, for example). Here Python opens the
file and OpenCV only decodes or encodes the bytes. Flags, parameters and return values
are the same as for cv2.imread and cv2.imwrite.
"""

from contextlib import contextmanager
from pathlib import Path
import os
import tempfile

import cv2
import numpy as np


class WriteError(OSError):
    """An output could not be written (disk full, folder blocked, drive gone...).

    Its own type, because the next photo would fail the same way: a run stops on it.
    """


@contextmanager
def writing(path):
    try:
        yield
    except WriteError:
        raise
    except OSError as e:
        error = WriteError(e.errno, e.strerror or str(e), str(path))
        error.winerror = getattr(e, "winerror", None)
        raise error from e


RAW_EXTS = {".cr2", ".nef", ".arw", ".dng", ".orf", ".srw"}


def file_type(path):
    """The ending of the file name in small letters, or ".jpg" for a JPEG that is named like a RAW.

    Phones and sharing apps sometimes save an ordinary JPEG as IMG_1.DNG. LibRaw can't open it, so the
    first bytes decide, not the name.
    """
    suffix = Path(path).suffix.lower()
    if suffix in RAW_EXTS:
        try:
            with open(path, "rb") as f:
                if f.read(3) == b"\xff\xd8\xff":
                    return ".jpg"
        except OSError:                 # missing or locked: whoever opens it says so
            pass
    return suffix


def imread_any(path, flags=cv2.IMREAD_COLOR):
    try:
        return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)
    except (OSError, cv2.error):        # missing or locked file; empty file
        return None


def write_image(path, image, params=()):
    ok, data = cv2.imencode(Path(path).suffix, image, list(params))
    if not ok:
        raise ValueError(f"could not encode {Path(path).name}")
    path = Path(path)
    with writing(path):
        # Same directory keeps the rename atomic, including on a different output drive.
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
            temporary = Path(f.name)
            try:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
                f.close()
                os.replace(temporary, path)
            finally:
                f.close()
                temporary.unlink(missing_ok=True)


def imwrite_any(path, image, params=()):
    try:
        write_image(path, image, params)
    except (OSError, ValueError):       # read-only folder, full disk
        return False
    return True


def extra_path(output, suffix):
    """New backups always live under extras, even if a legacy sibling exists."""
    output = Path(output)
    return output.parent / "extras" / (output.stem + suffix + output.suffix)


def existing_extra(path):
    """Prefer the current backup, falling back to the old flat layout for resume."""
    legacy = path.parent.parent / path.name
    return legacy if not path.exists() and legacy.is_file() else path


def remove_extra(path):
    path.unlink(missing_ok=True)
    (path.parent.parent / path.name).unlink(missing_ok=True)
