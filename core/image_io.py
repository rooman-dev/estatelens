"""Read and write images at any path.

    imread_any(path, flags)          -> image, or None if it can't be read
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


def imread_any(path, flags=cv2.IMREAD_COLOR):
    try:
        return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)
    except (OSError, cv2.error):        # missing or locked file; empty file
        return None


def write_image(path, image, params=()):
    ok, data = cv2.imencode(Path(path).suffix, image, list(params))
    if not ok:
        raise ValueError(f"could not encode {Path(path).name}")
    with writing(path), open(path, "wb") as f:      # not tofile(): that hides the cause of an error
        try:
            f.write(data)
            f.flush()
        except OSError:                             # disk full: don't leave half a photo behind
            f.close()
            Path(path).unlink(missing_ok=True)
            raise


def imwrite_any(path, image, params=()):
    try:
        write_image(path, image, params)
    except (OSError, ValueError):       # read-only folder, full disk
        return False
    return True
