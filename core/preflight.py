"""Checks made once before a run, so a run that can't save its photos never starts.

    check_output(out_dir, needed) -> None, or raises WriteError / NotEnoughSpace
    bracket_bytes(...)            -> disk space one bracket's files may take

The size is an estimate on the safe side: a photo saved at JPEG quality 95 measured
well under 1 byte per pixel, so 1 byte is used. Files an earlier run left behind are
overwritten, so their size is taken off.
"""

import os
import shutil
from pathlib import Path

from core.image_io import writing
from core.memory_guard import frame_megapixels

BYTES_PER_PIXEL = 1.0
WEB_COPY_BYTES = 3 * 2**20      # 2048 px on the long edge
RESERVE_BYTES = 100 * 2**20     # for temporary files, and so the disk isn't filled to the last byte


class NotEnoughSpace(Exception):
    """The output disk can't hold the run. The message is written for the user."""


def bracket_bytes(bracket, full_copies, web_copy, half_size):
    """Estimated size of one bracket's files: `full_copies` full photos, and the web copy."""
    largest = max((Path(f["path"]) for f in bracket), key=lambda p: p.stat().st_size)
    try:
        pixels = frame_megapixels(largest, half_size) * 1e6
    except Exception:                       # unreadable: its own bracket reports that later
        pixels = largest.stat().st_size
    return pixels * BYTES_PER_PIXEL * full_copies + (WEB_COPY_BYTES if web_copy else 0)


def size_text(size):
    return f"{size / 2**30:.1f} GB" if size >= 2**30 else f"{max(size, 0) / 2**20:.0f} MB"


def check_writable(folder):
    """Create `folder` if needed and prove a file can be written there. Raises WriteError.

    os.access() is not reliable on Windows, so a small file is really written and deleted.
    """
    folder = Path(folder)
    probe = folder / f".estatelens_test_{os.getpid()}"
    with writing(folder):
        folder.mkdir(parents=True, exist_ok=True)
        try:
            probe.write_bytes(b"test")
        finally:
            probe.unlink(missing_ok=True)


def check_output(out_dir, needed):
    """Raise if the output folder can't be written to or lacks `needed` bytes."""
    check_writable(out_dir)
    if (Path(out_dir) / "web").is_dir():
        check_writable(Path(out_dir) / "web")
    try:
        free = shutil.disk_usage(out_dir).free
    except OSError:                         # some network folders don't say
        return
    if needed > 0 and needed + RESERVE_BYTES > free:
        raise NotEnoughSpace(f"Not enough free space in the output folder: this run needs about "
                             f"{size_text(needed + RESERVE_BYTES)} and {size_text(free)} is free. "
                             "Free some space or choose another output folder.")
