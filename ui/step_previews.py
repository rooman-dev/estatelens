"""Small copies of one photo after each processing step, for the step strip and the viewer.

Display only: nothing in the pipeline reads them back. Every copy is written to a temporary
folder as it arrives; the last KEEP photos also stay in memory. That folder is deleted when the
window closes, so save() first copies a finished photo's pictures and step reports next to the database, and
load() brings them back when the shoot is opened again. They are used only while the finished file
is still the one they were made with. The worker thread writes while the window reads, so every
access takes the lock.
"""

import hashlib
import json
import shutil
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtGui import QImage

PREVIEW_LONG_EDGE = 1200
KEEP = 10                   # photos whose previews stay in memory
SAVED_PHOTOS = 300          # the oldest are deleted above this


def saved_folder(output):
    """One folder per finished photo, next to the database; data/ is never committed."""
    from core import scheduler      # here, not at the top: the sky gallery uses this file without the database
    return scheduler.DEFAULT_DB.with_name("step_previews") / hashlib.sha1(str(Path(output).resolve()).encode()).hexdigest()[:16]


def stamp(output):
    """Tells whether the finished file is still the same one."""
    stat = Path(output).stat()
    return [stat.st_size, stat.st_mtime_ns]


def downscale(img, long_edge=PREVIEW_LONG_EDGE):
    """Shrink to `long_edge` on the long side. Never enlarges."""
    scale = min(1.0, long_edge / max(img.shape[:2]))
    if scale == 1.0:
        return img
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def to_qimage(rgb):
    """RGB uint8 array -> QImage that owns its pixels (the array may be freed after)."""
    rgb = np.ascontiguousarray(rgb)
    h, w, _ = rgb.shape
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def to_array(image):
    """The other way round: an RGB array of a QImage."""
    image = image.convertToFormat(QImage.Format_RGB888)
    rows = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())
    return rows[:, :3 * image.width()].reshape(image.height(), image.width(), 3).copy()


class StepPreviews:
    def __init__(self):
        self._folder = tempfile.TemporaryDirectory(prefix="estatelens_steps_", ignore_cleanup_errors=True)
        self._lock = threading.RLock()
        self._files = {}                    # (photo, step) -> file
        self._memory = OrderedDict()        # photo -> {step: QImage}, most recently used last

    def put(self, photo, step, rgb):
        """Keep a copy of `rgb`, the full photo after `step`. The array itself is not changed."""
        small = downscale(rgb)
        image = to_qimage(small)
        ok, data = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        with self._lock:
            path = Path(self._folder.name) / f"{photo}_{step}.jpg"
            path.write_bytes(data.tobytes() if ok else b"")
            self._files[photo, step] = path
            self._remember(photo)[step] = image

    def _remember(self, photo):
        images = self._memory.setdefault(photo, {})
        self._memory.move_to_end(photo)
        while len(self._memory) > KEEP:
            self._memory.popitem(last=False)
        return images

    def has(self, photo, step):
        with self._lock:
            return (photo, step) in self._files

    def get(self, photo, step):
        """The preview as a QImage, or None if there is none."""
        with self._lock:
            path = self._files.get((photo, step))
            if path is None:
                return None
            images = self._remember(photo)
            if step not in images:
                image = QImage(str(path))
                if image.isNull():
                    del self._files[photo, step]
                    return None
                images[step] = image.convertToFormat(QImage.Format_RGB888)
            return images[step]

    def drop(self, photo, *steps):
        """Forget these steps of a photo, or all of them."""
        with self._lock:
            for key in [k for k in self._files if k[0] == photo and (not steps or k[1] in steps)]:
                path = self._files.pop(key)
                if path.parent == Path(self._folder.name):      # a saved one stays until it is saved again
                    path.unlink(missing_ok=True)
                self._memory.get(photo, {}).pop(key[1], None)

    def clear(self):
        with self._lock:
            for photo in {k[0] for k in self._files}:
                self.drop(photo)
            self._memory.clear()

    def save(self, photo, output, steps):
        """Keep the pictures and step reports of a finished photo for the next session."""
        folder = saved_folder(output)
        with self._lock:
            files = {step: path for (index, step), path in self._files.items() if index == photo}
            if not files:
                return
            new = folder.with_name(folder.name + "_new")
            shutil.rmtree(new, ignore_errors=True)
            new.mkdir(parents=True)
            for step, path in files.items():
                shutil.copyfile(path, new / f"{step}.jpg")
            reports = {name: {**report, "t0": None} for name, report in steps.items()}
            (new / "steps.json").write_text(json.dumps({"stamp": stamp(output), "steps": reports}), encoding="utf-8")
            shutil.rmtree(folder, ignore_errors=True)
            new.replace(folder)
            for step, path in files.items():
                if path.parent == folder:               # it was read from there; it still is
                    self._files[photo, step] = folder / f"{step}.jpg"
        others = sorted((p for p in folder.parent.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
        for old in others[:-SAVED_PHOTOS]:
            shutil.rmtree(old, ignore_errors=True)

    def load(self, photo, output):
        """Bring back what save() kept. The step reports, or None if there is nothing for this finished file."""
        folder = saved_folder(output)
        try:
            kept = json.loads((folder / "steps.json").read_text(encoding="utf-8"))
            if kept["stamp"] != stamp(output):
                return None
            with self._lock:
                for path in folder.glob("*.jpg"):
                    self._files.setdefault((photo, path.stem), path)
            return kept["steps"]
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def close(self):
        with self._lock:
            self._files, self._memory = {}, OrderedDict()
            self._folder.cleanup()


def keep_preview(previews, photo, step, picture):
    """Store one preview; True if it worked. A full disk or low memory must never stop a run.

    `picture` is an RGB array, or a function that reads one.
    """
    if previews is None:
        return False
    try:
        previews.put(photo, step, picture() if callable(picture) else picture)
        return True
    except Exception:
        return False
