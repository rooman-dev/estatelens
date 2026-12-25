"""Technical errors and warnings in everyday words, for rows, notices and captions.

    plain_error(exception or text) -> one plain sentence; the original goes to the log
    plain_warning(text)            -> a pipeline warning reworded
    run_summary(...)               -> "10 finished, 2 need a look, 1 failed"
"""

import errno
import logging
import re

from core.image_io import WriteError
from core.memory_guard import NotEnoughMemory

log = logging.getLogger(__name__)

UNKNOWN = "Something unexpected went wrong. The technical details are in the console window."

# Windows' own codes first: they say more than the errno Python derives from them.
_WINERROR = {2: "missing", 3: "missing", 5: "denied", 15: "gone", 19: "readonly", 21: "gone", 32: "in use",
             33: "in use", 39: "full", 53: "gone", 55: "gone", 59: "gone", 64: "gone", 67: "gone", 112: "full",
             206: "long", 1117: "gone", 1167: "gone"}
_ERRNO = {errno.ENOSPC: "full", errno.EACCES: "denied", errno.EPERM: "denied", errno.EROFS: "readonly",
          errno.ENOENT: "missing", errno.ENODEV: "gone", errno.ENXIO: "gone", errno.EIO: "gone",
          errno.ENAMETOOLONG: "long", errno.EEXIST: "not a folder", errno.ENOTDIR: "not a folder"}

_OUTPUT_GONE = "The output folder can't be reached. Check that its drive is still connected."
_WRITING = {
    "full": "The output disk is full. Free some space or choose another output folder.",
    "denied": "Photos can't be saved in the output folder: Windows refused access, or a photo there is open in "
              "another program.",
    "readonly": "The output drive is read-only. Choose another output folder.",
    "in use": "A photo in the output folder is open in another program. Close it and try again.",
    "missing": _OUTPUT_GONE,
    "gone": _OUTPUT_GONE,
    "long": "The output folder's path is too long for Windows. Choose a shorter one.",
    "not a folder": "The output folder can't be used: a file with that name is in the way.",
}
_READING = {
    "full": "The disk is full. Free some space and try again.",
    "denied": "Windows refused access to a file that is needed.",
    "readonly": "The drive is read-only.",
    "in use": "A file that is needed is open in another program. Close it and try again.",
    "missing": "A file that is needed can't be found. It may have been moved or deleted.",
    "gone": "The drive can't be reached. Check that it is still connected.",
    "long": "A file's path is too long for Windows.",
    "not a folder": "That folder can't be used: a file with that name is in the way.",
}

_NO_MEMORY = "There wasn't enough free memory. Close other programs and try again."
_BAD_PHOTO = "One of the photos can't be read. It may be damaged."
# (what the technical text contains, plain sentence). Compared in lower case.
_TEXTS = (
    ("insufficient memory", _NO_MEMORY),
    ("out of memory", _NO_MEMORY),
    ("not enough memory", _NO_MEMORY),
    ("unable to allocate", _NO_MEMORY),
    ("could not read", _BAD_PHOTO),
    ("libraw", _BAD_PHOTO),
    ("frames have different sizes", "The photos in this bracket have different sizes (different cameras, lenses or "
                                    "zoom settings)."),
    ("unsupported frame type", "One of the photos has a format that isn't supported."),
)
_TECHNICAL = re.compile(r"\[(WinError|Errno)|OpenCV\(|error: \(|Traceback|torch|CUDA|NoneType|object (has|is)|"
                        r"argument|broadcast|shape|array|dtype|unpack|0x[0-9a-f]+|[A-Za-z]:\\|\w+Error\b", re.I)


def is_low_memory(error):
    text = f"{type(error).__name__} {error}".lower()
    return isinstance(error, (MemoryError, NotEnoughMemory)) or any(
        key in text for key, sentence in _TEXTS if sentence == _NO_MEMORY)


def plain_error(error):
    """`error` (an exception, or text) as one plain sentence."""
    text = str(error).strip()
    name = type(error).__name__
    log.warning("%s: %s", name, text)
    if isinstance(error, NotEnoughMemory):
        return text
    if isinstance(error, MemoryError):
        return _NO_MEMORY
    if isinstance(error, OSError):
        kind = _WINERROR.get(getattr(error, "winerror", None)) or _ERRNO.get(error.errno)
        if kind:
            return (_WRITING if isinstance(error, WriteError) else _READING)[kind]
        if isinstance(error, WriteError):
            return "A photo couldn't be saved in the output folder."
    searched = f"{name} {text}".lower()         # rawpy's errors name LibRaw only in their type
    for key, sentence in _TEXTS:
        if key in searched:
            return sentence
    # Our own messages are already sentences for the user; anything else is for a programmer.
    own = isinstance(error, (str, ValueError)) or type(error).__module__.startswith("core.")
    if not own or not text or _TECHNICAL.search(text):
        return UNKNOWN
    return text[0].upper() + text[1:] + ("" if text[-1] in ".!?" else ".")


_WARNINGS = (
    (re.compile(r"(\d+) frame\(s\) from another lens left out"),          # as saved by earlier versions
     lambda m: left_out(int(m[1]))),
    (re.compile(r"some files have no EXIF timestamp; grouping by filename order(?:, (\d+) frames per bracket)?"),
     lambda m: "Some photos don't say when they were taken, so they were grouped by file name"
               + (f", {m[1]} per bracket" if m[1] else "")),
    (re.compile(r"(\d+) of (\d+) frames changed too much to de-ghost: check for ghosts"),
     lambda m: f"Too much moved in {m[1]} of {m[2]} photos: check for double edges"),
    (re.compile(r"incomplete bracket skipped \((\d+) of (at least )?(\d+)\): "),
     lambda m: f"Incomplete bracket skipped, {m[1]} of {m[2] or ''}{m[3]} photos: "),
)


def left_out(count):
    return f"{count} exposure{'' if count == 1 else 's'} left out: taken with another lens"


def plain_warning(text):
    for pattern, plain in _WARNINGS:
        text = pattern.sub(plain, text)
    return text


def run_summary(finished, look, failed=0):
    """`finished` counts every photo with a saved result; `look` says how many of those have a warning."""
    return (f"{finished} finished" + (f", {look} need{'s' if look == 1 else ''} a look" if look else "")
            + (f", {failed} failed" if failed else ""))
