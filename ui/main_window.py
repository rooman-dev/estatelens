"""Main window: pick a folder, see the brackets, fuse them on a background thread.

Uses the throwaway core/prototype.py for scanning and fusion.

Threading rule: workers never touch widgets. They emit signals, and Qt delivers
those to slots on the main (GUI) thread, which is the only place widgets change.
Preview decoding runs on its own thread, separate from the scan/fuse worker, so
clicking around the list never locks the toolbar or collides with a running job.

Contrast and saturation are post-processing: they run on the fused result, not the
brackets. The fuse_to_image() result is kept in temporary files for the last
FUSED_CACHE_SIZE brackets, so moving a slider re-runs only enhance_and_save() on the
cached image, on a third thread. A bracket is re-fused only when its cached image is gone
or was fused with different upstream options (half size, align, straighten).

EchoLearn: each fused bracket is classified by SceneSense on the worker thread.
Selecting a classified bracket shows what echolearn.get_defaults(scene) suggests, with an
Apply button; nothing moves on its own. Releasing a slider logs the value against the
global default. Brackets that aren't classified (not fused yet, or classification
failed) get no suggestion and log nothing.

The controls of Straighten, Colour and Export (self.controls) edit one of two things. With a
photo selected they show and change that photo's own values (_manual). Otherwise they show and
change the values of the shoot (_shoot), which the next Process uses for every photo without
its own. A finished photo is made again from the first step whose value changed (PostWorker).

AeroSwap sky replacement (processing/aeroswap.py) is part of Process when
"Replace skies" is ticked (the default): after each output is written, a photo
with real sky gets a clear blue sky and the untouched version is kept as
*_nosky.jpg; interiors and photos without real sky are left as they are. The
same step runs again after a slider change, because that rewrites the JPEG.

The manual sky tools start from the untouched version and run on another worker
thread. Preview sky checks a downscaled copy: if real sky is present it shows the photo
with a clear blue sky; if not, it shows what was detected and why it was left
alone. The user may choose their own sky photo instead, and Save sky version
redoes the replacement at full resolution into a separate file. Neither preview
nor save modifies the original fused JPEG.
"""

import json
import os
import shutil
import sys
import tempfile
import time
import weakref
from collections import OrderedDict
from contextlib import closing
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import rawpy
from PySide6.QtCore import QObject, QRunnable, Qt, QThread, QThreadPool, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QAction, QColor, QDesktopServices, QImage, QImageIOHandler, QImageReader, QPixmap
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel, QListWidgetItem, QMainWindow, QMenu,
    QMessageBox, QSpinBox, QStackedWidget, QVBoxLayout, QWidget,
)

from core import desktop_jobs, echolearn, manual, scheduler
from core.image_io import existing_extra, WriteError, file_type, imread_any, writing
from core.memory_guard import TILED_NOTE, NotEnoughMemory, choose_tile_size
from core.staged import StagedOutput
from core.preflight import bracket_bytes, check_output
from core.truevertical import CROPPED, MIN_KEPT, Turn, crop_photo, cut_words, hand_note
from core.prototype import (
    BRACKET_SIZE, DAMAGED_FILE, JPEG_EXTS, RAW_EXTS, JPEG_ONLY_WARNING, NO_EXIF_WARNING, TIFF_EXTS, brightness, describe_exposure,
    bracket_warnings, enhance, enhance_and_save, exposure_order, find_frames, has_timestamps, fuse_to_image, group_brackets, is_jpeg_only, is_pair,
    is_own_output, pair_stem, unsupported_warning,
)
from models.scenesense_net import detail_shown
from processing import aeroswap, datashield, tonesync, scenesense, sky_presets, window_sky
from processing.adjust import LIMIT, adjust
from processing.lumamerge import lift_dark_room
from processing.single_image import prepare_single
from processing.quality_gate import check_bracket, flag_missing_exposure, plain_reasons
from processing.scenesense import classify_scene, is_exterior
from processing.sky_replace import read_rgb
from ui.compare import CompareDialog, line_up
from ui.room_light import RoomLightDialog
from ui.zoom import Zoom
from ui.sky_gallery import SkyGallery
from ui.messages import is_low_memory, plain_error, plain_warning, run_summary
from ui.manual_controls import Choice, Control, Removal, StepTools
from ui.motion import Toast, fade_window_in
from ui.backdrop import PHOTO, SKY, sky_picture
from ui.start_page import TILES, RecentSignals, RecentTask, ScanPage, StartPage, shoot_name
from ui.step_previews import PREVIEW_LONG_EDGE, StepPreviews, downscale, keep_preview, to_array, to_qimage
from ui.style import T, apply_theme, dark_title_bar
from ui.viewer import ImagePane, Viewer
from ui.work_page import PhotoCard, ToolButton, ToolColumn, WorkPage
from ui.steps import NO_PREVIEW, NOT_KEPT, NOT_RUN, PICTURES, BY_ID, STEPS, Photo, StepPanel, StepStrip, changed, tell, warning_pages
from ui.widgets import (
    KEPT, MODULES, SCENE_ROLE, QUALITY_ROLE, STEPS_ROLE, THUMB_ROLE, UPDATING, WORK_WORDS, AnimatedButton, BracketList,
    ElidedLabel, FolderCard, PickBox, ProgressBar, Slider, ToggleSwitch, app_logo, count_photos, modules_done, new_pipeline_record,
    pipeline_summary, row_warnings, update_pipeline_record, window_icon, describe_output, divider, field_label, help_text,
)

WARNING_COLOR = QColor(T.WARNING)
OK_COLOR = QColor(T.SUCCESS)
FAIL_COLOR = QColor(T.DANGER)
THUMB_LONG_EDGE = 720       # the "now processing" card's picture
FUSED_CACHE_SIZE = 4        # a 24MP fused RGB image is ~72 MB
LIGHTING = 40               # percent: how strongly the ground takes the light of the new sky
SLIDER_SCALE = 100          # QSlider holds ints; value 150 means 1.50
CONTRAST_RANGE = (1.0, 3.0, 0.1)    # min, max, step
SATURATION_RANGE = (1.0, 2.0, 0.05)
SLIDER_SETTLE_MS = 300      # merges bursts of wheel/arrow-key steps into one run
MEMORY_RETRIES = 3          # when a bracket doesn't fit in memory: this many more tries,
MEMORY_WAIT_S = 5.0         # this far apart, before the run is paused
PAUSED_FOR_MEMORY = "Not enough free memory: close other apps, then press Resume"
LOW_MEMORY = "low memory"
MAX_SUBFOLDERS = 5          # folders offered when the chosen one has no photos itself
NOT_APPLIED = "adjustment not applied"
# "Run on this photo": where each step starts, and the reports of what then runs again. "photo": from the RAW files.
RUN_FROM = {"exposures": "photo", "merge": "photo", "straighten": "straighten", "scene": "scene", "colour": "colour",
            "sky": "sky", "match": "match", "export": "export"}
RUN_ORDER = ("photo", "straighten", "scene", "colour", "sky", "match", "export")
RUNS = {"straighten": ("straighten", "scene", "enhance", "sky", "web"), "scene": ("scene", "enhance", "sky", "web"),
        "colour": ("enhance", "sky", "web"), "sky": ("sky", "web"), "match": ("tone", "web"), "export": ("web",)}
ASK = aeroswap._ASK_SCENESENSE      # no verdict known: AeroSwap asks SceneSense itself
LIKE_A_ROOM = 0.5           # set to Exterior by hand, but the network finds outdoors less likely than this
ROOM_REASON = "looks like a room"
SAVED_AS_IT_WAS = "The saved photo has not changed."
LIGHT_NEEDS = "Room Light works on a finished photo."
ROOM_NOTICE = "This looks like a room. For sky seen through a window, set Scene back and use Try window sky."
RUN_CLICK_GUARD_S = 0.6     # Process turns into Cancel: ignore the second click of a double-click
SCENE_NAMES = {"kitchen": "Kitchen", "bathroom": "Bathroom", "bedroom-living": "Bedroom / living",
               "exterior": "Exterior", "other": "Other interior"}
SCENE_WORDS = {"kitchen": "kitchens", "bathroom": "bathrooms", "bedroom-living": "bedrooms and living rooms",
               "exterior": "exteriors", "other": "other photos"}


@dataclass
class SkyPreview:
    """One bracket's AeroSwap check, made on the downscaled preview copy."""
    verdict: object          # SceneSense: True exterior, False interior, None unsure
    probability: object      # sky probability at preview size, or None if not run
    overlay: object          # QImage with detected sky tinted, or None
    preview: object          # QImage with the sky replaced, or None if skipped
    coverage: object         # share of the photo detected as sky, or None
    reason: object           # why the sky was not replaced, or None
    sky_path: object = None
    warning: object = None   # the light of the sky may not match the photo, or None

    @property
    def applied(self):
        return self.preview is not None

    @property
    def night(self):
        """A night or dusk photo: it keeps its sky unless the user picks a blue-hour one."""
        return aeroswap.is_night(self.reason)

    @property
    def can_choose(self):
        """Whether another sky is worth trying. Around trees, the check depends on the sky."""
        return self.applied or self.night or "around trees" in (self.reason or "")


def network_answer(output):
    """What SceneSense itself last said about a finished photo: (label, P(outdoors)), or (None, None)."""
    with closing(scheduler.connect(scheduler.DEFAULT_DB)) as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='scene_classifications'").fetchone():
            return None, None
        row = conn.execute("SELECT label, scores FROM scene_classifications WHERE source=? AND call='classify_scene' "
                           "ORDER BY id DESC LIMIT 1", (str(Path(output).resolve()),)).fetchone()
    return (row[0], json.loads(row[1]).get("exterior")) if row else (None, None)


def corrected_answer(correction, label, outdoors):
    """is_exterior()'s answer for a photo whose scene the user set. The network's own (`label`, `outdoors`) counts
    again when the scene is set back to it, and when a photo set to Exterior looks like a room: its sky is then
    never replaced automatically."""
    room = correction == "exterior" and outdoors is not None and outdoors < LIKE_A_ROOM
    if room or (correction == label and outdoors is not None):
        return scenesense.scene_decision(outdoors)[:2]
    return correction == "exterior", 1.


def sky_refusal(reason, sky_path):
    """Why a sky was not used, in plain words for a pop-up."""
    reason = reason or ""
    if "unsure around trees" in reason:
        return f"{sky_presets.name(sky_path) if sky_path else 'This sky'} would leave a pale edge around the trees. " \
               "Try a brighter sky."
    if "mask" in reason or "after edge refinement" in reason:
        return "The app can't tell exactly where the sky ends in this photo, so it left it alone."
    if "SceneSense" in reason:
        return "This looks like a room, so its sky was left alone." if "interior" in reason else \
            "The app is not sure this photo was taken outdoors, so it left the sky alone."
    if aeroswap.is_night(reason):
        return "This is a night or dusk photo, so it keeps its own sky. Only a blue-hour sky can be used here."
    if "too little sky" in reason:
        return "There is too little sky in this photo to replace."
    if "top edge" in reason:
        return "The sky does not reach the top of this photo, so it was left alone."
    return f"The sky was not replaced: {reason[:1].lower() + reason[1:]}".rstrip(".") + "."


@dataclass(frozen=True)
class FuseSettings:
    """Upstream options. A cached fused image is only valid for the settings it was made with."""
    half_size: bool
    align: bool
    straighten: bool


# --- preview image loading ------------------------------------------------------

def load_before_image(path, half_size=True):
    """The middle exposure rendered the way the camera would.

    Returns (RGB uint8 image, (width, height) of the frame at full resolution).
    The size is reported separately because a RAW is decoded at half_size for
    speed, so the array is half the dimensions the photographer actually shot.

    Deliberately NOT core.prototype.load_image. That one passes no_auto_bright so
    fusion sees the true exposure differences between frames, which leaves a single
    frame looking dark and flat; next to the fused result it would flatter the
    pipeline rather than show it honestly. Here rawpy's defaults are what we want:
    the same ~1% histogram stretch and sRGB gamma (2.222, 4.5) a camera applies to
    its own JPEG. Camera white balance matches what fusion used.
    """
    # TIFF and JPEG are already developed, so they need no rendering decisions:
    # what is in the file is what the camera (or the previous tool) produced.
    if file_type(path) in TIFF_EXTS | JPEG_EXTS:
        img = imread_any(path, cv2.IMREAD_COLOR if file_type(path) in JPEG_EXTS else cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"could not read {path.name}")
        if img.dtype != np.uint8:  # same rescale as the prototype; these are already sRGB
            img = (img.astype(np.float32) * (255.0 / np.iinfo(img.dtype).max)).astype(np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (img.shape[1], img.shape[0])
    with rawpy.imread(str(path)) as raw:
        # iwidth/iheight are the full-resolution postprocessed dimensions (verified
        # to match a full decode exactly), so they survive the half_size shortcut.
        # They are the sensor's, though: a camera held on its side is only turned when decoding.
        full_size = upright_size(raw.sizes)
        # half_size keeps a 24MP decode quick; it still lands well above PREVIEW_LONG_EDGE.
        return raw.postprocess(use_camera_wb=True, output_bps=8, half_size=half_size), full_size


def upright_size(sizes):
    """(width, height) of a RAW as it is meant to be seen; flip 5 and 6 are quarter turns."""
    return (sizes.iheight, sizes.iwidth) if sizes.flip in (5, 6) else (sizes.iwidth, sizes.iheight)


def load_thumbnail(path, long_edge=THUMB_LONG_EDGE):
    """A small, quick picture of one frame for the "now processing" card (display only).

    For a RAW file this is the camera's own embedded JPEG preview, which takes a few
    milliseconds to read instead of a full decode, so it does not slow the run down.
    Only when a RAW has no usable preview is it decoded at half size. Returns a QImage.
    """
    suffix = file_type(path)
    if suffix in TIFF_EXTS | JPEG_EXTS:
        # IMREAD_COLOR gives 8-bit and applies the EXIF rotation; JPEGs decode at 1/4 size directly.
        img = imread_any(path, cv2.IMREAD_REDUCED_COLOR_4 if suffix in JPEG_EXTS else cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"could not read {path.name}")
        return to_qimage(downscale(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), long_edge))
    with rawpy.imread(str(path)) as raw:
        flip = raw.sizes.flip
        width, height = upright_size(raw.sizes)
        try:
            thumb = raw.extract_thumb()
        except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
            thumb = None
        rgb = None
        if thumb is not None and thumb.format == rawpy.ThumbFormat.JPEG:
            bgr = cv2.imdecode(np.frombuffer(thumb.data, np.uint8), cv2.IMREAD_COLOR)
            rgb = None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        elif thumb is not None and thumb.format == rawpy.ThumbFormat.BITMAP:
            rgb = thumb.data
        if rgb is None:
            rgb = raw.postprocess(use_camera_wb=True, output_bps=8, half_size=True)    # already upright
        elif (rgb.shape[1] > rgb.shape[0]) != (width > height):
            # Some cameras store the preview unrotated: turn it the way the photo is meant to be seen.
            rgb = np.rot90(rgb, -1 if flip == 6 else 1)
    return to_qimage(downscale(rgb, long_edge))


class PreviewSignals(QObject):
    frames = Signal(int, int, object, object)
    early = Signal(int, int, object, object, object)        # while scanning: also the bracket itself
    full = Signal(object, object, str)


def load_frames(bracket):
    images = []
    for frame in bracket:
        try:
            images.append(load_thumbnail(frame["path"], 400))
        except Exception:
            images.append(None)
    return images


def raw_size(path):
    """(width, height) of a camera file as it is seen, without decoding it. None if it can't be read."""
    try:
        if file_type(path) in JPEG_EXTS | TIFF_EXTS:
            reader = QImageReader(str(path))
            size = reader.size()
            if reader.transformation() & QImageIOHandler.TransformationRotate90:
                size.transpose()
            return (size.width(), size.height()) if size.isValid() else None
        with rawpy.imread(str(path)) as raw:
            return upright_size(raw.sizes)
    except Exception:
        return None


def frame_labels(bracket, images, result):
    """Rank by exposure when known, otherwise use the gate's measured brightness."""
    metrics = (result or {}).get("metrics", {}).get("frames", {})
    pairs = list(zip(bracket, images))
    if is_pair(bracket):
        return [(image, f"{'RAW' if file_type(f['path']) in RAW_EXTS else 'JPEG'} · {describe_exposure(f, bracket)}")
                for f, image in pairs]
    if all(brightness(f) for f in bracket):
        pairs.sort(key=lambda pair: exposure_order(pair[0]))
    else:
        pairs.sort(key=lambda pair: metrics.get(pair[0]["path"].name, {}).get("mean_level", 0))
    labelled = []
    for i, (frame, image) in enumerate(pairs):
        role = {0: "Dark", len(pairs)-1: "Bright", len(pairs)//2: "Middle"}.get(i, f"Frame {i+1}")
        if len(pairs) == 1:
            role = "Single photo"
        labelled.append((image, f"{role} · {describe_exposure(frame, bracket)}"))
    return labelled


def load_detail(signals, token, paths, previews):
    try:
        before = to_qimage(load_before_image(paths[0], half_size=False)[0])
        after = to_qimage(read_rgb(paths[1]))
        if previews:
            aligned, _ = line_up(*previews, full=(before, after))
            if aligned is not None:
                before = aligned
        signals.full.emit(token, (before, after), "")
    except Exception as exc:
        signals.full.emit(token, None, plain_error(exc))


class ThumbnailSignals(QObject):
    ready = Signal(int, int, object, str)     # generation, bracket index, QImage or None, error


class ThumbnailTask(QRunnable):
    """Loads one bracket's picture on Qt's shared thread pool; reports through ThumbnailSignals."""

    def __init__(self, generation, index, path, signals):
        super().__init__()
        self.generation, self.index, self.path, self.signals = generation, index, path, signals

    def run(self):
        try:
            self.signals.ready.emit(self.generation, self.index, load_thumbnail(self.path), "")
        except Exception as e:
            self.signals.ready.emit(self.generation, self.index, None, str(e))


def describe_sizes(index, before_size, after_size, half_size, straightened=None, cropped=False):
    """Caption for a before/after pair, in real pixels rather than display pixels.

    Dimensions can differ for two unrelated reasons -- the half-size decode option
    and the perspective crop -- so only name the crop when the output is smaller
    than half-size alone would explain. A couple of pixels of rounding slack keeps
    an odd-numbered sensor dimension from reading as a crop. Without straightening
    (`straightened` False, or None if unknown), lining up hand-held frames cut the edges.
    `cropped`: the user cut something off.
    """
    (before_w, before_h), (after_w, after_h) = before_size, after_size
    if (before_w, before_h) == (after_w, after_h):
        return f"Photo {index + 1}: {before_w}×{before_h}, unchanged"

    expected_w, expected_h = (before_w // 2, before_h // 2) if half_size else (before_w, before_h)
    notes = []
    if half_size:
        notes.append("half size")
    if after_w < expected_w - 2 or after_h < expected_h - 2:
        notes.append("cropped by hand" if cropped else "cropped by perspective correction" if straightened else
                     "cropped" if straightened is None else "cropped to the area every frame shows")
    suffix = f" ({', '.join(notes)})" if notes else ""
    return f"Photo {index + 1}: {before_w}×{before_h} → {after_w}×{after_h}{suffix}"


def fit_preview(path):
    """Ask Qt's JPEG decoder for preview pixels directly, keeping the native dimensions."""
    if file_type(path) in JPEG_EXTS:
        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        size = reader.size()                                    # as stored, before turning
        turned = bool(reader.transformation() & QImageIOHandler.TransformationRotate90)
        if max(size.width(), size.height()) > PREVIEW_LONG_EDGE:
            reader.setScaledSize(size.scaled(PREVIEW_LONG_EDGE, PREVIEW_LONG_EDGE, Qt.KeepAspectRatio))
        image = reader.read()
        if image.isNull():
            raise ValueError(f"could not read {path.name}")
        return image, (size.height(), size.width()) if turned else (size.width(), size.height())
    image, size = load_before_image(path)
    return to_qimage(downscale(image)), size


class PreviewWorker(QObject):
    """Decodes one before/after pair off the GUI thread."""

    # index, before QImage, after QImage, (before size, after size) in real pixels, error
    ready = Signal(int, object, object, object, str)
    finished = Signal()

    def __init__(self, index, before_path, after_path):
        super().__init__()
        self.index = index
        self.before_path = before_path
        self.after_path = after_path

    @Slot()
    def run(self):
        try:
            before, before_size = fit_preview(self.before_path)
            after, after_size = fit_preview(self.after_path)
            self.ready.emit(self.index, before, after, (before_size, after_size), "")
        except Exception as e:
            self.ready.emit(self.index, None, None, None, plain_error(e))
        finally:
            self.finished.emit()


class SceneCorrectionWorker(QObject):
    """Persist the correction, then make the saved photo match it: an interior gets its own
    sky back, an exterior gets the new sky. Only the sky and the web copy are redone."""
    ready = Signal(int, str, str)
    redone = Signal(int, bool, str)         # index, whether the sky and web copy worked, row note; before ready
    step_changed = Signal(int, str, str, str)
    preview_ready = Signal(int, str)
    finished = Signal()

    def __init__(self, index, label, paths, replace_sky=True, web_export=True,
                 sky_path=sky_presets.DEFAULT, strength=aeroswap.LIGHTING_STRENGTH, previews=None, web=None):
        super().__init__()
        self.index, self.label, self.web = index, label, web or {}      # web: options for web_step()
        self.previews = previews
        self.source, self.output = paths
        self.replace_sky, self.web_export = replace_sky, web_export
        self.sky_path, self.strength = sky_path, strength

    def report(self, step, status, note=""):
        self.step_changed.emit(self.index, step, status, note)

    def keep(self, step, picture):
        if keep_preview(self.previews, self.index, step, picture):
            self.preview_ready.emit(self.index, step)

    def apply_sky(self):
        """Replace the sky of the saved photo. Returns (worked, note for the list row)."""
        if existing_extra(aeroswap.nosky_path(self.output)).is_file():
            self.report("sky", "done", "sky replaced, original kept as *_nosky.jpg")
            return True, " · sky replaced"
        if not self.replace_sky:
            self.report("sky", "skipped", "off")
            return True, ""
        untoned = existing_extra(tonesync.untoned_path(self.output)).is_file()
        web = self.web_export or datashield.web_path(self.output).exists()
        errors = []
        note, _final = finish_output(read_rgb(self.output), self.output, self.source, True, web, self.report,
                                     errors, self.sky_path, self.strength, exterior=True, preview=self.keep,
                                     web=self.web)
        if untoned:     # finish_output drops that copy: it has no new sky
            self.report("tone", "done", "matched before the scene was corrected")
            if self.previews is not None:
                self.previews.drop(self.index, "tone")      # it shows the old sky
        return not errors, note

    @Slot()
    def run(self):
        try:
            exterior = self.label == "exterior"
            self.report("scene", "done", f"{self.label.replace('_', ' ')} · corrected")
            restored = web = False
            answer = corrected_answer(self.label, *network_answer(self.output))
            with closing(scheduler.connect(scheduler.DEFAULT_DB)) as conn, conn:
                scenesense.correct_scene(conn, self.output, self.label)
                conn.execute("UPDATE jobs SET settings=json_set(settings, '$.scene', ?, '$.corrected', "
                             "json('true'), '$.group', ?) WHERE output_path=? AND "
                             "json_extract(settings, '$.desktop_run') IS NOT NULL",
                             (self.label, tonesync.scene_group(*answer), str(self.output.resolve())))
                original = existing_extra(aeroswap.nosky_path(self.output))
                if not exterior and original.is_file():
                    # Restore the actual pre-sky bytes, including after a tone pass.
                    web = datashield.web_path(self.output).exists()
                    if web:
                        datashield.web_step(read_rgb(original), self.source, self.output, **self.web)
                    tonesync.remove_untoned(self.output)
                    original.replace(self.output)
                    restored = True
            if exterior and not answer[0]:              # looks like a room: every file stays as it is
                replaced = existing_extra(aeroswap.nosky_path(self.output)).is_file()
                self.report("sky", *(("done", "sky replaced, original kept as *_nosky.jpg") if replaced else
                                     ("done", f"kept: {ROOM_REASON}") if self.replace_sky else ("skipped", "off")))
            elif exterior:
                self.redone.emit(self.index, *self.apply_sky())
            else:
                self.report("sky", *(("done", "kept: interior") if self.replace_sky else ("skipped", "off")))
                if restored:
                    if self.previews is not None:
                        self.previews.drop(self.index, "sky", "tone", "web")
                    self.report("tone", "skipped", "undone together with the sky")
                    if web:
                        self.report("web", "done", "web copy saved")
                        self.keep("web", lambda: read_rgb(datashield.web_path(self.output)))
                self.redone.emit(self.index, True, "")
            self.ready.emit(self.index, self.label, "")
        except Exception as exc:
            self.ready.emit(self.index, self.label, plain_error(exc))
        finally:
            self.finished.emit()


class SkyPreviewWorker(QObject):
    """Check for sky with AeroSwap on a downscaled copy; the fused JPEG is not changed."""

    ready = Signal(int, object, str)  # index, SkyPreview, error
    finished = Signal()

    def __init__(self, index, after_path, sky_path=sky_presets.DEFAULT,
                 strength=aeroswap.LIGHTING_STRENGTH, exterior=ASK, night=0.0):
        super().__init__()
        self.index, self.night = index, night
        self.after_path = after_path
        self.sky_path, self.strength, self.exterior = sky_path, strength, exterior

    @Slot()
    def run(self):
        try:
            fused = imread_any(self.after_path, cv2.IMREAD_COLOR)
            if fused is None:
                raise ValueError(f"could not read {self.after_path.name}")
            small = downscale(fused)
            verdict = aeroswap.scene_verdict(small) if self.exterior is ASK else self.exterior
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            # A confident interior is skipped before the model runs.
            probability = None if verdict is False else aeroswap.sky_probability(rgb)
            result = aeroswap.replace_sky(rgb, verdict, prob=probability,
                                          sky_path=self.sky_path, strength=self.strength, night=self.night)
            overlay = (to_qimage(aeroswap.overlay_mask(rgb, probability))
                       if probability is not None else None)
            preview = to_qimage(result.image) if result.applied else None
            self.ready.emit(self.index, SkyPreview(verdict, probability, overlay, preview,
                                                   result.sky_fraction, result.reason, self.sky_path,
                                                   result.warning), "")
        except Exception as e:
            self.ready.emit(self.index, None, plain_error(e))
        finally:
            self.finished.emit()


class SkyCompositeWorker(QObject):
    """Preview the replacement with a sky photo the user chose instead of the blue sky."""

    ready = Signal(int, object, object, str, str)  # index, QImage, sky path, light warning, error
    finished = Signal()

    def __init__(self, index, fused_path, sky_path, verdict, probability, strength, night=0.0):
        super().__init__()
        self.index, self.night = index, night
        self.fused_path = fused_path
        self.sky_path = sky_path
        self.verdict = verdict
        self.probability = probability
        self.strength = strength

    @Slot()
    def run(self):
        try:
            fused = downscale(read_rgb(self.fused_path))
            result = aeroswap.replace_sky(fused, self.verdict, sky_path=self.sky_path,
                                          prob=self.probability, strength=self.strength, chosen=True, night=self.night)
            if not result.applied:
                raise ValueError(result.reason)
            self.ready.emit(self.index, to_qimage(result.image), self.sky_path, result.warning or "", "")
        except Exception as e:
            self.ready.emit(self.index, None, self.sky_path, "", plain_error(e))
        finally:
            self.finished.emit()


class SkySaveWorker(QObject):
    """Redo the replacement at full resolution and save it as a separate file."""

    done = Signal(int, object, str)  # index, output path, error
    finished = Signal()

    def __init__(self, index, fused_path, sky_path, verdict, output_path, strength, night=0.0):
        super().__init__()
        self.index, self.night = index, night
        self.fused_path = fused_path
        self.sky_path = sky_path          # None: the generated clear blue sky
        self.verdict = verdict
        self.output_path = output_path
        self.strength = strength

    @Slot()
    def run(self):
        try:
            aeroswap.save_sky_version(self.fused_path, self.output_path, self.verdict,
                                      sky_path=self.sky_path, strength=self.strength, night=self.night)
            self.done.emit(self.index, self.output_path, "")
        except Exception as e:
            self.done.emit(self.index, self.output_path, plain_error(e))
        finally:
            self.finished.emit()


class WindowSkyWorker(QObject):
    """Try a sky behind the window glass of an indoor photo, at full size. Writes only if given an output path."""

    ready = Signal(int, object, object, object, str)  # index, QImage or None, sky path, sky share, why not
    done = Signal(int, object, str)                   # index, output path, error (saving only)
    finished = Signal()

    def __init__(self, index, photo_path, bracket, sky_path, output_path=None):
        super().__init__()
        self.index, self.photo_path, self.bracket = index, photo_path, bracket
        self.sky_path, self.output_path = sky_path, output_path

    @Slot()
    def run(self):
        image, share, problem = None, None, ""
        try:
            result = window_sky.replace_window_sky(read_rgb(self.photo_path), window_sky.darkest_exposure(self.bracket),
                                                   self.sky_path)
            share, problem = result.sky_fraction, result.reason or ""
            if result.applied and self.output_path:
                aeroswap.write_version(result.image, self.output_path)
            elif result.applied:
                image = to_qimage(downscale(result.image))
        except Exception as e:
            problem = plain_error(e)
        if self.output_path:
            self.done.emit(self.index, self.output_path, problem)
        else:
            self.ready.emit(self.index, image, self.sky_path, share, problem)
        self.finished.emit()


def photo_subfolders(folder):
    """[(subfolder, number of photos)] directly inside `folder`, most photos first. Reads names only."""
    found = []
    for sub in sorted(p for p in folder.iterdir() if p.is_dir()):
        try:
            names = [p for p in sub.iterdir() if p.is_file() and not is_own_output(p)]
        except OSError:
            continue                        # a folder Windows won't let us read
        raws = {pair_stem(p) for p in names if p.suffix.lower() in RAW_EXTS}
        count = sum(p.suffix.lower() in RAW_EXTS | TIFF_EXTS
                    or (p.suffix.lower() in JPEG_EXTS and pair_stem(p) not in raws) for p in names)
        if count:
            found.append((sub, count))
    return sorted(found, key=lambda item: -item[1])


class ScanCancelled(Exception):
    pass


class ScanWorker(QObject):
    """Finds files and groups them into brackets."""

    read = Signal(int, int)                 # photo files read so far, all photo files
    grouped = Signal(int, object)           # one of the first photos has all its frames: its number, its bracket
    recovery = Signal(object)
    subfolders = Signal(object)             # [(folder, photo count)] when only its subfolders have photos
    finished = Signal(object, object, str)  # brackets, warnings, error message ("" if none)

    def __init__(self, folder, frames_per_bracket=BRACKET_SIZE):
        super().__init__()
        self.folder = folder
        self.frames_per_bracket = frames_per_bracket   # used only for files without EXIF timestamps
        self.cancelled = False              # set by the window; the scan stops after the current file
        self._frames, self._grouped = [], 0

    def on_file_read(self, read, total):
        if self.cancelled:
            raise ScanCancelled
        self.read.emit(read, total)
        good = [frame for frame in self._frames if not frame["damage"]]
        if self._grouped < TILES and good and has_timestamps(good) and not any(
                frame.get("jpeg") for frame in good):
            # The last photo may still get another frame; the ones before it have theirs.
            brackets, _warnings = group_brackets(good, self.frames_per_bracket)
            for i in range(self._grouped, min(TILES, len(brackets) - 1)):
                self.grouped.emit(i, brackets[i])
                self._grouped = i + 1

    @Slot()
    def run(self):
        try:
            unsupported = unsupported_warning(self.folder)
            skipped = [unsupported] if unsupported else []
            frames = find_frames(self.folder, self.on_file_read, self._frames)
            if not frames:
                inside = photo_subfolders(self.folder)
                if inside:
                    self.subfolders.emit(inside)
                    self.finished.emit([], skipped, "")
                    return
                self.finished.emit([], skipped + ["No RAW, TIFF or JPEG photos found"], "")
                return
            rows = desktop_jobs.lookup(self.folder)
            if rows:
                count = json.loads(rows[0]["settings"])["frames_per_bracket"]
                saved_brackets, saved_warnings = group_brackets(frames, count)
                saved = desktop_jobs.match(rows, saved_brackets)
                if saved:
                    self.recovery.emit(saved)
                    self.finished.emit(saved_brackets, skipped + saved_warnings, "")
                    return
            brackets, warnings = group_brackets(frames, self.frames_per_bracket)
            self.finished.emit(brackets, skipped + warnings, "")
        except ScanCancelled:
            self.finished.emit([], [], "")
        except Exception as e:
            self.finished.emit([], [], plain_error(e))


class QualitySignals(QObject):
    checked = Signal(int, int, object)       # generation, bracket index, check_bracket() result


class QualityTask(QRunnable):
    """Runs the quality gate on one bracket, on the window's small thread pool."""

    def __init__(self, generation, index, bracket, signals):
        super().__init__()
        self.generation, self.index, self.signals = generation, index, signals
        self.paths = [f["path"] for f in bracket]

    def run(self):
        start = time.perf_counter()
        try:
            result = check_bracket(self.paths)
        except Exception as e:               # a fault in the check must not stop a good bracket
            result = {"verdict": "warn", "reasons": [f"The quality check failed: {plain_error(e)}"], "metrics": {}}
        self.signals.checked.emit(self.generation, self.index, {**result, "secs": time.perf_counter() - start})


class SliderCache:
    """A lossless temporary copy shared by the worker and GUI until its last user releases it."""

    def __init__(self, image):
        self.file = tempfile.NamedTemporaryFile(suffix=".npy")
        weakref.finalize(self, self.file.close)
        np.save(self.file, image, allow_pickle=False)
        self.file.flush()

    def read(self):
        self.file.seek(0)
        return np.load(self.file, allow_pickle=False)


@dataclass
class Kept:
    """What a finished photo can be made again from, without merging it again."""
    fused: object           # SliderCache: straightened, before contrast and colour
    merged: object = None   # SliderCache: before straightening
    turn: object = None     # truevertical.Turn


def colour_and_save(image, path, colour):
    """The Colour step with one photo's values. Writes the photo and returns it."""
    image = adjust(image, colour["brightness"], colour["warmth"], colour["shadows"])
    return enhance_and_save(image, path, colour["clahe_clip"], colour["saturation"])


@lru_cache(maxsize=64)
def web_copy_facts(path, _changed):
    """[(name, value)] about a web copy, read from the file. `_changed`: its size and time, for the cache."""
    size = QImageReader(str(path)).size()
    try:
        location = datashield.location_data(path)
    except (OSError, ValueError):
        return []
    kb = Path(path).stat().st_size / 1024
    return [("Web size", f"{size.width()} × {size.height()}, " + (f"{kb:.0f} KB" if kb < 1000 else f"{kb / 1024:.1f} MB")),
            ("Location", "In the photo" if location else "Not in the photo")]


def recognise(image, out_path):
    """SceneSense's answers for the straightened photo, or None for a photo it can't classify.

    One answer, from the image before contrast and colour, for the label, the sky step and tone
    matching: those come later and cannot change it.
    """
    try:
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)        # SceneSense expects BGR
        label, confidence = classify_scene(bgr, source=str(out_path.resolve()), db_path=scheduler.DEFAULT_DB)
        correction = scenesense.saved_correction(out_path, scheduler.DEFAULT_DB)
        answer = (corrected_answer(correction, *network_answer(out_path)) if correction else
                  is_exterior(bgr, db_path=None))
        label = correction or label
        return {"scene": label, "confidence": confidence, "corrected": bool(correction),
                "group": tonesync.scene_group(*answer), "verdict": aeroswap.verdict_of(*answer)}
    except Exception:
        return None                     # EchoLearn just skips this photo


class FuseWorker(QObject):
    """Processes brackets one at a time, reporting progress through signals.

    Nothing starts unless the output folder can be written to and has room. A bracket that
    fails doesn't stop the run, but a write error does: the next photo would fail the same way.

    `indices` limits the run to those brackets (re-fusing one after a cache miss);
    signals always carry the bracket's real index.
    """

    bracket_started = Signal(int)
    # index, Kept (or None if there was no room for it), FuseSettings it was made with
    fused_ready = Signal(int, object, object)
    # index, success, output name or error, middle-exposure path, output path
    bracket_done = Signal(int, bool, str, object, object)
    fused_size_mode = Signal(int, bool)  # index, requested output resolution
    scene_ready = Signal(int, str, float, bool)   # index, label, confidence, user corrected
    verdict_ready = Signal(int, object)  # index, outdoors: True, False or None (unsure); decides the sky step
    returned = Signal(int)               # index; not processed after all, still to do
    recognised = Signal(int, object)     # as PostWorker's, for one photo that was made again
    paused = Signal()                    # memory stayed too low: the rest of the run is waiting for Resume
    run_checked = Signal()               # the output folder is fine: processing starts now
    problem_found = Signal(int)          # index; an optional step failed, the photo itself is saved
    stopped = Signal(str)                # why the run ended early, in plain words; before finished
    finished = Signal(int, int, bool)  # processed (with or without problems), failed, cancelled
    tone_done = Signal(object)         # {bracket index: row note} after the whole-shoot tone step
    # index, step id (see PIPELINE_STEPS), status (running, done, skipped, failed, waiting), note.
    # Reporting only: nothing in the pipeline reads it back.
    step_changed = Signal(int, str, str, str)
    preview_ready = Signal(int, str)   # index, step id: a new small copy is in `previews`

    def __init__(self, brackets, out_dir, settings, clahe_clip, saturation, indices=None,
                 replace_sky=True, web_export=True, tone_sync=False, *, saved=None,
                 frames_per_bracket=BRACKET_SIZE, track=True,
                 sky_path=sky_presets.DEFAULT, strength=aeroswap.LIGHTING_STRENGTH, previews=None,
                 shoot=None, by_hand=None):
        super().__init__()
        self.shoot = shoot or {**manual.defaults(), "colour": {
            **manual.COLOUR, "clahe_clip": clahe_clip, "saturation": saturation}}
        self.by_hand = by_hand or {}    # {index: values set by hand}
        self.previews = previews    # StepPreviews, or None
        self._held = []             # when one photo is made again: its previews, until that has worked
        self.brackets = brackets
        self.out_dir = out_dir
        self.settings = settings
        self.replace_sky = replace_sky
        self.web_export = web_export
        self.tone_sync = tone_sync
        self.saved = saved
        self.track = track
        self.sky_path, self.strength = sky_path, strength
        self.options = dict(asdict(settings), **manual.shoot_options(self.shoot),
                            replace_sky=replace_sky, web_export=web_export, tone_sync=tone_sync,
                            frames_per_bracket=frames_per_bracket, lighting=strength,
                            sky_preset=sky_path.name if sky_path else None)
        if sky_path and sky_path not in sky_presets.PRESETS:
            self.options["sky_file"] = str(sky_path)        # the user's own sky photo, to find it again
        self.indices = list(range(len(brackets))) if indices is None else list(indices)
        self._cancelled = False
        self._running_step = None   # (index, step) last reported as running, to mark failed on an error

    def report(self, index, step, status, note=""):
        """Emit one step change for the pipeline view."""
        self._running_step = (index, step) if status == "running" else None
        self.step_changed.emit(index, step, status, note)

    def keep(self, index, step, picture):
        """Save a small copy of the photo after `step`, for the window only."""
        if self.previews is None:
            return
        if self.track:
            if keep_preview(self.previews, index, step, picture):
                self.preview_ready.emit(index, step)
            return
        try:
            self._held.append((step, downscale(picture() if callable(picture) else picture).copy()))
        except Exception:
            pass

    def replace_previews(self, index):
        """The photo was made again: its new previews take the place of the old ones."""
        if self.previews is not None:
            self.previews.drop(index)
            for step, picture in self._held:
                if keep_preview(self.previews, index, step, picture):
                    self.preview_ready.emit(index, step)
        self._held = []

    def cancel(self):
        # Called directly from the GUI thread, not through a signal: this worker's
        # thread is busy inside run() and would not process a queued call until it ended.
        self._cancelled = True

    @Slot()
    def run(self):
        conn = None
        self.processed = self.failed = 0
        try:
            check_output(self.out_dir, self.space_needed())
            if self.track:
                conn = scheduler.connect(scheduler.DEFAULT_DB)
                self.ids = desktop_jobs.queue(conn, self.brackets, self.indices, self.out_dir,
                                              self.options, self.saved, self.by_hand)
            if self.track and self.previews is not None:
                for i in self.indices:
                    self.previews.drop(i)
            self.run_checked.emit()
            self.process_jobs(conn)
        except Exception as e:
            self.stopped.emit(plain_error(e))
        finally:
            if conn is not None:
                conn.close()
            self.finished.emit(self.processed, self.failed, self._cancelled)

    def tile_size_when_free(self, i, bracket, half_size):
        """choose_tile_size, with a few more tries while memory is short. None if cancelled meanwhile."""
        for attempt in range(MEMORY_RETRIES + 1):
            try:
                return choose_tile_size(bracket, half_size)
            except NotEnoughMemory:
                if attempt == MEMORY_RETRIES:
                    raise
            self.report(i, "memory", "running", f"low memory: trying again in {MEMORY_WAIT_S:.0f} s "
                                                f"({attempt + 1} of {MEMORY_RETRIES})")
            until = time.monotonic() + MEMORY_WAIT_S
            while time.monotonic() < until:
                if self._cancelled:
                    return None
                time.sleep(0.05)

    def hand_back(self, conn, i):
        """Bracket i was started but not processed: put it back in the queue."""
        if conn:
            scheduler.set_status(conn, self.ids[i], "pending")
        self._running_step = None
        self.returned.emit(i)

    def destination(self, i):
        if self.saved:
            return Path(self.saved.rows[i]["output_path"])
        return desktop_jobs.output_path(self.out_dir, self.brackets[i])

    def process_jobs(self, conn):
        stop = None
        tone_items = []
        if self.saved and self.tone_sync:
            for i in self.saved.done:
                row = self.saved.rows[i]
                paths = json.loads(row["bracket_files"])
                out = self.destination(i)
                tone_items.append({"name": out.stem, "out_path": out, "index": i,
                                   "source_path": Path(paths[len(paths)//2]),
                                   "group": json.loads(row["settings"])["group"], "web": self.web_options(i)})

        for i in self.indices:
            bracket = self.brackets[i]
            if self._cancelled or stop:
                break
            # Same ordering as prototype.main(): dark to bright when EXIF allows it.
            if all(brightness(f) is not None for f in bracket):
                bracket = sorted(bracket, key=exposure_order)
            # Only here is the bracket in exposure order, so only here do we know
            # which frame is the normal exposure. Tell the UI rather than let it guess.
            middle_path = bracket[len(bracket) // 2]["path"]
            out_path = self.destination(i)
            if conn:
                scheduler.set_status(conn, self.ids[i], "running")
            self.bracket_started.emit(i)
            values = manual.effective(self.shoot, self.by_hand.get(i))
            # A finished photo that is made again is only replaced once everything has worked.
            stage = None if self.track else StagedOutput(out_path)
            write_path = stage.path if stage else out_path
            half_size = self.settings.half_size
            self.report(i, "memory", "running")
            try:
                tile_size = self.tile_size_when_free(i, bracket, half_size)
            except NotEnoughMemory:
                if self.track:      # every bracket after this one would fail the same way
                    self.hand_back(conn, i)
                    stop = PAUSED_FOR_MEMORY
                    self.paused.emit()
                    break
                self.failed += 1
                self.bracket_done.emit(i, False, LOW_MEMORY, None, None)
                break
            except Exception as e:  # an unreadable file, for example: reported below like any other failure
                tile_size = e
            if tile_size is None:
                self.hand_back(conn, i)
                break
            try:
                if isinstance(tile_size, Exception):
                    raise tile_size
                memory_note = TILED_NOTE if tile_size else None
                self.report(i, "memory", "done", memory_note or ("half size" if half_size else "full size fits"))
                warnings = []

                def progress(step, status, note="", index=i):
                    self.report(index, step, status, note)

                merged, info, angle = [], {}, values["straighten"]["angle"]
                crop = values["crop"]

                def preview(step, picture, index=i):
                    if step in ("merge", "read"):       # what an angle set by hand starts from
                        try:
                            merged.append(SliderCache(picture))
                        except OSError:
                            pass
                    self.keep(index, step, picture)

                if len(bracket) == 1:
                    image, perspective_note = prepare_single(middle_path, half_size, self.settings.straighten,
                                                             progress, preview, angle=angle, info=info, crop=crop)
                elif tile_size:
                    image, perspective_note, _, _ = scheduler.fuse_tiled_to_image(
                        bracket, half_size, self.settings.align, tile_size,
                        do_perspective=self.settings.straighten, warnings=warnings, progress=progress,
                        preview=preview, angle=angle, info=info, crop=crop)
                else:
                    image, perspective_note = fuse_to_image(
                        bracket, half_size, self.settings.align, self.settings.straighten, warnings,
                        progress=progress, preview=preview, angle=angle, info=info, crop=crop)
                turn = info.get("turn") or Turn()
                self.fused_size_mode.emit(i, half_size)
                try:
                    cache = Kept(SliderCache(image), merged[-1] if merged else None, turn)
                except OSError:
                    cache = None  # a slider edit can still re-run the job
                if self.track:
                    self.fused_ready.emit(i, cache, self.settings)
                brighten, found = values["room"]["brighten_rooms"], None
                if brighten:                # the scene decides, so it is asked before Colour
                    self.report(i, "scene", "running")
                    found = recognise(image, out_path)
                    image = lift_dark_room(image, bool(found) and found["verdict"] is False)
                self.report(i, "enhance", "running", "contrast, colour, writing the JPEG")
                if stage:
                    stage.__enter__()
                enhanced = colour_and_save(image, write_path, values["colour"])
                self.report(i, "enhance", "done", out_path.name)
                self.keep(i, "base", image)
                self.keep(i, "enhance", enhanced)
            except Exception as e:
                if stage:
                    stage.__exit__()
                reason = plain_error(e)
                if not self.track and is_low_memory(e):
                    reason = LOW_MEMORY
                if self._running_step is not None and self._running_step[0] == i:
                    self.report(i, self._running_step[1], "failed", reason)
                if conn:
                    scheduler.set_status(conn, self.ids[i], "failed", error=reason)
                self.failed += 1
                self.bracket_done.emit(i, False, reason, None, None)
                if isinstance(e, WriteError):
                    stop = reason
            else:
                label, confidence, correction, verdict = None, 0., None, None
                group = tonesync.UNSURE_GROUP   # ToneSync group; unclassified brackets are left alone
                if not brighten:
                    self.report(i, "scene", "running")
                    found = recognise(image, out_path)
                if found:
                    label, confidence, correction = found["scene"], found["confidence"], found["corrected"]
                    group, verdict = found["group"], found["verdict"]
                    self.scene_ready.emit(i, label, confidence, correction)
                    self.report(i, "scene", "done", str(label).replace("_", " "))
                else:
                    self.report(i, "scene", "skipped", "couldn't classify")
                self.verdict_ready.emit(i, verdict)
                errors = []
                note, _final = finish_output(enhanced, write_path, middle_path,
                                             self.replace_sky, self.web_export, errors=errors,
                                             sky_path=self.sky_path, strength=self.strength, exterior=verdict,
                                             progress=lambda step, status, note, i=i: self.report(
                                                 i, step, status, note), preview=preview,
                                             web=self.web_options(i))
                if stage:
                    try:
                        if errors:
                            raise errors[0]
                        stage.commit()
                    except Exception as e:
                        self._held = []
                        self.failed += 1
                        self.bracket_done.emit(i, False, LOW_MEMORY if is_low_memory(e) else plain_error(e), None, None)
                        break
                    finally:
                        stage.__exit__()
                    self.fused_ready.emit(i, cache, self.settings)
                    if found:
                        self.recognised.emit(i, found)
                    self.replace_previews(i)
                if self.tone_sync:
                    self.report(i, "tone", "waiting", "runs after the whole shoot")
                else:
                    self.report(i, "tone", "skipped", "off")
                note = f" · {straighten_note(perspective_note, turn.angle if angle is None else angle)}" + note if perspective_note else note
                if memory_note:
                    warnings.insert(0, memory_note)
                prefix = "".join(f"⚠ {plain_warning(w).lstrip('⚠ ')} · " for w in warnings)
                if conn:
                    # All requested JPEGs have been published before we mark this complete.
                    desktop_jobs.record_result(conn, self.ids[i], group, label, half_size, memory_note,
                                               prefix, plain_error(errors[0]) if errors else None,
                                               confidence, bool(correction), turn.angle,
                                               " · ".join(p for p in note.split(" · ") if p.startswith(KEPT)))
                self.processed += 1
                tone_items.append({"name": out_path.stem, "out_path": out_path, "source_path": middle_path,
                                   "group": group, "index": i, "web": self.web_options(i)})
                self.bracket_done.emit(i, True, prefix + out_path.name + note, middle_path, out_path)
                if errors:
                    self.problem_found.emit(i)
                stop = next((plain_error(e) for e in errors if isinstance(e, WriteError)), None)
        if self.tone_sync and not self._cancelled and not stop and tone_items:
            for item in tone_items:
                self.report(item["index"], "tone", "running", "whole shoot")
            # A crash during ToneSync can leave a mixture of original and corrected JPEGs.
            # Measure the same originals, in the same order, as an uninterrupted run.
            tone_items.sort(key=lambda item: item["index"])
            if self.saved:
                for item in tone_items:
                    original = existing_extra(tonesync.untoned_path(item["out_path"]))
                    if original.exists():
                        original.replace(item["out_path"])
            notes, error = self.run_tone_step(tone_items)
            if conn and not error:
                with conn:
                    conn.executemany("UPDATE jobs SET tone_result = ? WHERE job_id = ?",
                                     [(note, self.ids[i]) for i, note in notes.items()])
            for item in tone_items:
                if notes[item["index"]].startswith("tone matched"):     # its files were written again
                    out = item["out_path"]
                    self.keep(item["index"], "tone", lambda: read_rgb(out))
                    if self.web_export:
                        self.keep(item["index"], "web", lambda: read_rgb(datashield.web_path(out)))
            for index, row_note in notes.items():
                self.report(index, "tone", "failed" if error else "done", row_note)
            self.tone_done.emit(notes)
            if error:
                for index in notes:
                    self.problem_found.emit(index)
                if isinstance(error, WriteError):
                    stop = plain_error(error)
        elif self.tone_sync:
            for item in tone_items:
                self.report(item["index"], "tone", "skipped", "the run stopped early" if stop else "cancelled")
        if stop:
            self.stopped.emit(stop)

    def web_options(self, i):
        return manual.web_options(manual.effective(self.shoot, self.by_hand.get(i))["export"])

    def space_needed(self):
        """Estimated bytes this run adds to the disk. Files from an earlier run are overwritten."""
        needed = 0
        for i in self.indices:
            bracket = self.brackets[i]
            out = self.destination(i)
            full_web = self.web_export and self.web_options(i).get("max_long_edge", 1) is None
            needed += bracket_bytes(bracket, 1 + self.replace_sky + self.tone_sync + full_web, self.web_export,
                                    self.settings.half_size)
            for old in (out, aeroswap.nosky_path(out), tonesync.untoned_path(out), datashield.web_path(out)):
                if old.is_file():
                    needed -= old.stat().st_size
        return needed

    def run_tone_step(self, items):
        """Whole-shoot ToneSync after every bracket is written; returns ({index: row note}, error or None)."""
        try:
            outcome = tonesync.tone_step(items, web_export=self.web_export)
        except Exception as e:  # outputs stay as written; report on every row
            note = f"tone matching didn't finish: {plain_error(e)}"
            return {item["index"]: note for item in items}, e
        return {item["index"]: tonesync.short_note(*outcome[item["name"]]) for item in items}, None


class PostWorker(QObject):
    """Makes one finished photo again from `start` on: "straighten" from its cached merged image, "scene",
    "colour" and "sky" from the cached straightened one, "match" and "export" from the finished file.
    The old files and previews are replaced only once every step has worked."""

    done = Signal(int, object, float, str)  # index, after QImage (None: unchanged), seconds taken, error ("" if none)
    redone = Signal(int, str, str)          # index, notes for its row, straighten note or ""; before done
    kept_ready = Signal(int, object)        # index, Kept with the newly straightened image
    recognised = Signal(int, object)        # index, what recognise() found in it
    step_changed = Signal(int, str, str, str)
    preview_ready = Signal(int, str)
    finished = Signal()

    def __init__(self, index, start, kept, values, out_path, source_path=None,
                 replace_sky=True, web_export=True, sky_path=sky_presets.DEFAULT,
                 strength=aeroswap.LIGHTING_STRENGTH, exterior=ASK, previews=None, photos=None):
        super().__init__()
        self.photos = photos            # only for "match": {index: (output path, ToneSync group)}
        self.index, self.start, self.kept, self.values = index, start, kept, values
        self.previews, self._held = previews, []
        self.sky_path, self.strength, self.exterior = sky_path, strength, exterior
        self.out_path = Path(out_path)
        self.source_path = source_path or out_path    # the bracket's normal exposure, for web-export metadata
        self.replace_sky = replace_sky
        self.web_export = web_export

    def report(self, step, status, note=""):
        self.step_changed.emit(self.index, step, status, note)

    def keep(self, step, picture):
        """Hold a small copy until the update has worked. Display only, so a failure is ignored."""
        try:
            self._held.append((step, downscale(picture() if callable(picture) else picture).copy()))
        except Exception:
            pass

    def show_previews(self, *stale):
        if self.previews is not None:
            self.previews.drop(self.index, *stale)
            for step, picture in self._held:
                if keep_preview(self.previews, self.index, step, picture):
                    self.preview_ready.emit(self.index, step)

    def finish(self, enhanced, stage):
        """Sky and web copy of the new photo; any failure ends the update."""
        errors = []
        note, final = finish_output(enhanced, stage.path, self.source_path, self.replace_sky, self.web_export,
                                    errors=errors, sky_path=self.sky_path, strength=self.strength,
                                    exterior=self.exterior, preview=self.keep, progress=self.report,
                                    web=manual.web_options(self.values["export"]))
        if errors:
            raise errors[0]
        return note, final

    def straighten(self):
        """(straightened image, note) with the photo's own angle, or as the automatic step had it, and its crop."""
        angle, turn = self.values["straighten"]["angle"], self.kept.turn
        self.report("straighten", "running")
        merged = self.kept.merged.read()
        if angle is None:
            image, note = turn.automatic(merged), turn.note
        else:
            image, note = turn.by_hand(merged, angle), hand_note(angle)
        image, note = crop_photo(image, note, self.values["crop"])
        self.report("straighten", "done", note)
        if note.startswith("perspective") or CROPPED in note:
            self.keep("straighten", image)
        return image, straighten_note(note, turn.angle if angle is None else angle)

    def export(self, stage):
        """Only the web copy, from the finished photo as it is on disk."""
        self.report("web", "running", "making the web copy")
        exported = datashield.web_step(read_rgb(self.out_path), self.source_path, stage.path,
                                       **manual.web_options(self.values["export"]))
        self.keep("web", lambda: read_rgb(datashield.web_path(stage.path)))
        stage.commit(web_only=True)
        self.report("web", "done", web_words(exported))
        self.show_previews("web")
        self.redone.emit(self.index, web_row(exported), "")

    def match(self, stage):
        """Match this photo to the others, which are only measured, and make its web copy again."""
        self.report("tone", "running", "this photo")
        status, reason, moved, picture = tonesync.match_one(self.photos, self.index)
        note = tonesync.short_note(status, reason, moved)
        before = tonesync.before_matching(self.out_path)
        if picture is None and before == self.out_path:     # it stays as it is
            self.report("tone", "done", note)
            self.redone.emit(self.index, f" · {note}", "")
            return None
        nosky, kept_sky = existing_extra(aeroswap.nosky_path(self.out_path)), aeroswap.nosky_path(stage.path)
        kept_sky.parent.mkdir(exist_ok=True)
        shutil.copy2(before, stage.path)
        if nosky.is_file():
            shutil.copy2(nosky, kept_sky)
        if picture is not None:
            tonesync.replace_output(stage.path, picture)
        final = read_rgb(stage.path)
        self.report("tone", "done", note)
        self.keep("tone", final)
        if self.web_export:
            self.report("web", "running", "making the web copy")
            exported = datashield.web_step(final, self.source_path, stage.path, **manual.web_options(self.values["export"]))
            self.report("web", "done", web_words(exported))
            self.keep("web", lambda: read_rgb(datashield.web_path(stage.path)))
        else:
            self.report("web", "skipped", "off")
        stage.commit()
        self.show_previews("tone", "web")
        self.redone.emit(self.index, f" · {note}", "")
        return to_qimage(downscale(final))

    def make(self, stage):
        if self.start == "export":
            return self.export(stage)
        if self.start == "match":
            return self.match(stage)
        straight = found = kept = None
        if self.start == "straighten":
            image, straight = self.straighten()
            kept = Kept(SliderCache(image), self.kept.merged, self.kept.turn)
        else:
            image = self.kept.fused.read()
        if self.start in ("straighten", "scene"):
            self.report("scene", "running")
            found = recognise(image, self.out_path)
            if found:
                self.exterior = found["verdict"]
            self.report("scene", *(("done", str(found["scene"]).replace("_", " ")) if found
                                   else ("skipped", "couldn't classify")))
        toned = existing_extra(tonesync.untoned_path(self.out_path)).is_file()
        if self.values["room"]["brighten_rooms"]:
            indoors = self.values["room"]["indoors"] = self.exterior is False
            image = lift_dark_room(image, indoors)
            self.keep("base", image)            # what the sliders' quick preview starts from
        elif kept:
            self.keep("base", image)
        # Sky starts from the photo as Colour leaves it. That picture is not kept, so it is made once more, with
        # the same values and result; Colour itself is not what runs, so it is not reported.
        colour = self.report if self.start != "sky" else lambda *_: None
        colour("enhance", "running", "contrast, colour, writing the JPEG")
        out = colour_and_save(image, stage.path, self.values["colour"])
        colour("enhance", "done", self.out_path.name)
        self.keep("enhance", out)
        note, final = self.finish(out, stage)
        stage.commit()
        self.show_previews(*(("straighten", "base") if kept else ()), "enhance", "sky", "tone", "web")
        if toned:
            self.report("tone", "skipped", "undone by the change")
        if kept:
            self.kept_ready.emit(self.index, kept)
        if found:
            self.recognised.emit(self.index, found)
        self.redone.emit(self.index, note, straight or "")
        # Build the preview from the array we already have instead of re-reading the JPEG.
        return to_qimage(downscale(final))

    @Slot()
    def run(self):
        start = time.perf_counter()
        try:
            with StagedOutput(self.out_path) as stage:
                after = self.make(stage)
            self.done.emit(self.index, after, time.perf_counter() - start, "")
        except Exception as e:
            self.done.emit(self.index, None, 0.0, LOW_MEMORY if is_low_memory(e) else plain_error(e))
        finally:
            self.finished.emit()


STRAIGHTEN_REASONS = (            # TrueVertical's reasons, in a few plain words for the list row
    ("by hand", "not straightened: set to 0 by hand"),
    ("already vertical", "already straight"),
    ("too large", "not straightened: lines unreliable"),
    ("less vertical", "not straightened: would make it worse"),
    ("could not be checked", "not straightened: couldn't verify"),
    ("too few", "not straightened: too few lines"),
)


STRAIGHTEN_WORDS = ("straightened", "not straightened", "already straight")


def signed(value):
    return f"{value:+d}" if value else "0"


def straighten_note(note, angle=0.0):
    """'perspective 6.7 deg' / 'no perspective (reason)' from fuse_to_image -> short row text.
    The note has no direction; `angle` gives it the sign the Wall tilt slider shows."""
    if not note:
        return "not straightened"
    if CROPPED in note:                 # what was cut off stays behind it as it is
        note, _, cut = note.partition(CROPPED)
        return f"{straighten_note(note, angle)}{CROPPED}{cut}"
    if note.startswith("perspective"):
        return f"straightened {'-' if angle < 0 else ''}{note.split()[1].lstrip('-')}°" + (" by hand" if note.endswith("by hand") else "")
    for key, text in STRAIGHTEN_REASONS:
        if key in note:
            return text
    return "not straightened"


def web_words(exported):
    return "web copy saved" if exported.exif_copied else "web copy saved, without camera details"


def web_row(exported):
    return " · web ✓" if exported.exif_copied else " · web ✓ (saved without camera details)"


def finish_output(enhanced, out_path, source_path, replace_sky, web_export, progress=None, errors=None,
                  sky_path=sky_presets.DEFAULT, strength=aeroswap.LIGHTING_STRENGTH, exterior=ASK, preview=None,
                  web=None):
    """The steps after the processed JPEG is written: AeroSwap sky step, then DataShield web export.

    Returns (short note for the list row, final RGB image). A failing step is
    reported in the note and its exception added to the list `errors`, if given; the
    processed JPEG already on disk is kept either way.
    `exterior` is SceneSense's verdict on the merged image (see aeroswap.sky_step).
    `progress`, if given, is told as each step starts and ends (see FuseWorker.step_changed).
    `preview`, if given, is called with (step, image or a function that reads it) when a step made a new image.
    `web`: options for datashield.web_step(), if they are not the usual ones.
    """
    preview = preview or (lambda step, picture: None)
    report = progress or (lambda step, status, note="": None)
    errors = [] if errors is None else errors
    final, notes = enhanced, []

    def clean(remove):
        """Delete an older run's copy, which no longer matches the output."""
        try:
            with writing(out_path):
                remove(out_path)
        except WriteError as e:
            notes.append(f"an older copy couldn't be removed: {plain_error(e)}")
            errors.append(e)

    clean(tonesync.remove_untoned)      # the output was just rewritten: any _untoned copy is stale
    if replace_sky:
        report("sky", "running", "looking for real sky")
        try:
            result = aeroswap.sky_step(enhanced, out_path, exterior, sky_path=sky_path, strength=strength)
            if result.applied:
                final = result.image
                notes.append("sky replaced")
                warning = getattr(result, "warning", None)
                if warning:
                    notes.append(warning)
                report("sky", "done", warning or "sky replaced, original kept as *_nosky.jpg")
                preview("sky", final)
            else:
                notes.append(f"sky kept: {aeroswap.short_reason(result.reason)}")
                report("sky", "done", f"kept: {aeroswap.short_reason(result.reason)}")
        except Exception as e:
            reason = plain_error(e)
            notes.append(f"sky replacement failed: {reason}")
            report("sky", "failed", reason)
            errors.append(e)
    else:
        clean(aeroswap.remove_stale_nosky)
        report("sky", "skipped", "off")
    if web_export:
        report("web", "running", "making the web copy")
        try:
            exported = datashield.web_step(final, source_path, out_path, **(web or {}))
            notes.append(web_row(exported).removeprefix(" · "))
            report("web", "done", web_words(exported))
            preview("web", lambda: read_rgb(datashield.web_path(out_path)))
        except Exception as e:
            reason = plain_error(e)
            notes.append(f"web copy failed: {reason}")
            report("web", "failed", reason)
            errors.append(e)
    else:
        clean(datashield.remove_web)
        report("web", "skipped", "off")
    return "".join(f" · {n}" for n in notes), final


def ended(thread):
    """Clean up after a QThread that said it finished, before its worker is let go of.

    Only here, in the window's own thread and once it has really stopped: when the thread deleted
    itself and its worker on its way out, Python could delete them too, which crashed the app now and then.
    """
    if thread is not None:
        thread.wait()
        thread.deleteLater()


def same_folder(a, b):
    """True if two paths are the same folder, however they are written."""
    try:
        return os.path.samefile(a, b)
    except OSError:                     # one of them doesn't exist yet
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


class Message(QLabel):
    """What the window has to say about the picture on screen; takes no room when there is nothing."""

    def __init__(self):
        super().__init__()
        self.setWordWrap(True)
        self.hide()

    def setText(self, text):
        super().setText(text)
        self.setVisible(bool(text))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("EstateLens")
        self.setWindowIcon(window_icon())
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1440, screen.width()), min(870, screen.height() - 32))      # 32: the title bar
        self.setMinimumSize(1140, 640)
        self.setAcceptDrops(True)

        self.input_dir = None
        self.output_dir = None
        self.brackets = []
        self.bracket_items = []  # header QListWidgetItem per bracket
        self.results = {}        # bracket index -> (middle exposure path, fused path)
        self._run_indices = []   # brackets of the current or last run
        self._problems = set()   # its brackets where an optional step failed
        self._fail_reasons, self._stop_reason = [], ""
        self._thread = None
        self._worker = None
        self._busy = self._processing = False
        self._close_pending = False
        self._recovery = None
        self._resuming = None
        self._cancelled_run = False
        self._paused = False             # the last run waits for memory; Process says Resume
        self._folder_just_opened = False
        self._before_adjustment = None   # (index, row text, colour, pipeline record) before a slider re-run
        # The step shown in the middle and on the right, for the photo selected in the grid.
        self._step = STEPS[0].id
        self._step_picked = False     # the user chose a step: a running photo no longer moves it along
        self._run_warnings = {}       # bracket index -> what its merge warned about
        self._saved_rows = {}         # bracket index -> what an earlier session saved about it
        # What each bracket went through in this session.
        self._pipeline = {}           # bracket index -> record from new_pipeline_record()
        self._pipeline_focus = None   # bracket the step strip shows
        self._live_index = None       # bracket being processed right now
        self._follow_live = True      # the strip jumps to each bracket as it starts
        self._run_active = False
        # Small pictures of the middle exposure, loaded off the GUI thread (display only).
        self._thumbs = {}             # bracket index -> QImage
        self._thumb_failed = set()
        self._thumb_loading = set()
        self._thumb_generation = 0    # bumped on every scan, so a late picture from an old folder is dropped
        self._thumb_pool = QThreadPool(self)
        self._thumb_pool.setMaxThreadCount(1)
        self._frame_cache = OrderedDict()
        self._raw_sizes = {}         # photo index -> (width, height) of its camera files
        self._frames_loading = set()
        self._frame_pool = QThreadPool(self)
        self._frame_pool.setMaxThreadCount(1)
        self._detail_pool = QThreadPool(self)
        self._detail_pool.setMaxThreadCount(1)
        self._signals = PreviewSignals()
        self._signals.frames.connect(self.on_frames_ready)
        self._signals.full.connect(self.on_detail_ready)
        self._signals.early.connect(self.on_early_frames)
        self._early = {}              # while scanning: photo number -> (its bracket, pictures, size)
        self._shown = None
        self._thumb_signals = ThumbnailSignals()   # no parent: a task finishing after close still has it
        self._thumb_signals.ready.connect(self.on_thumbnail_ready)
        self._compare = None          # the open compare popup, if any (display only)
        # Quality gate: every bracket is checked after a scan, at most two at a time.
        self._quality = {}            # bracket index -> check_bracket() result
        self._checks_left = 0         # Process waits until this is 0
        self._quality_generation = 0  # bumped on every scan, so a late result from an old one is dropped
        self._quality_pool = QThreadPool(self)
        self._quality_pool.setMaxThreadCount(2)
        self._quality_signals = QualitySignals()
        self._quality_signals.checked.connect(self.on_bracket_checked)
        self.step_previews = StepPreviews()     # small copies after each step, written by the workers
        self._lined_up = {}           # compare popup: before photos already lined up with their result

        # Previews get their own thread so decoding a RAW never locks the toolbar.
        self._preview_cache = {}     # bracket index -> (before QImage, after QImage)
        self._preview_thread = None
        self._preview_worker = None
        self._preview_stale = False
        self._preview_wanted = None  # index the user is currently asking to see
        self._preview_pending = None # queued while a decode is in flight
        self._results_half_size = {}     # bracket index -> half-size option its output was fused with
        self._corrections = {}
        self._scene_types = {}           # bracket index -> SceneSense label
        self._scene_details = {}         # bracket index -> {specific type: probability}, only shown
        self._straightened = {}          # bracket index -> was its perspective corrected
        self._verdicts = {}              # bracket index -> outdoors? True, False or None (unsure)
        self._applied = {}               # photo index -> (values its file was made with, those set by hand)
        self._sky_thread = None
        self._sky_worker = None
        self._sky_cache = {}             # bracket index -> SkyPreview
        self._sky_composite_cache = {}   # bracket index -> (replaced QImage, sky path, lighting percent, warning)
        self._sky_display_index = None   # overlay currently shown in the After pane
        self._sky_display_mode = None    # mask, composite, window, or None
        self._window_sky = None          # the sky in the window preview on screen
        self._skies = {}                 # finished photo whose sky was replaced -> the new sky (display only)

        # Fused images before post-processing, most recently used last.
        self._fused_cache = OrderedDict()  # bracket index -> (FuseSettings, temporary file)
        self._post_thread = None
        self._post_worker = None
        self._post_queue = []        # brackets whose sliders moved and that still need post-processing
        self._shoot = manual.defaults()   # the values for every photo that has none of its own
        self._manual = {}            # photo index -> {step: values set by hand}
        self._turn = {}              # photo index -> angle the automatic step chose (0: left alone)
        self._parked = {}            # (photo index, step) -> its manual values while Auto is on
        self._auto = {}              # finished photo index -> the shoot's values when it was made
        self._slider_target = None   # bracket the sliders show, or None for the batch values
        self._suggestion = None      # EchoLearn's (contrast, saturation) slider values for that bracket
        self._quick = None           # (photo index, step) of the quick preview on screen
        self._recognised = None      # what SceneSense found in the photo that was just straightened again
        self._ignore_clicks_until = 0.0
        self._refusing_one = False   # the current FuseWorker re-makes one bracket after a slider move
        self._run_one = None         # "Run on this photo": {"index", "new": it had no result, "room": its value before}
        self._match_next = None      # photo to match to the shoot again once its other steps are done
        self._check_started = {}     # photo index -> when its running quality check started
        self._post_timer = QTimer(self)
        self._post_timer.setSingleShot(True)
        self._post_timer.setInterval(SLIDER_SETTLE_MS)
        self._post_timer.timeout.connect(self.reprocess_selected)

        # --- widgets (names and behaviour as before; only their look changed) -------------
        # Each folder is one card that is both the button and the path display: the code below
        # calls input_button.clicked / setEnabled and input_label.setText, and both reach the card.
        self.input_button = FolderCard(
            "Input folder", "folder", "Choose a shoot folder",
            "Drop it here or click to browse", describe=lambda path: count_photos(
                path, RAW_EXTS, TIFF_EXTS, JPEG_EXTS))
        self.input_label = self.input_button
        # Shown only for folders whose files have no EXIF timestamps (see on_scan_finished).
        self.frames_label = field_label("Exposures per photo (no timestamps found)")
        self.frames_label.setWordWrap(True)
        self.frames_per_bracket = QSpinBox()
        self.frames_per_bracket.setRange(2, 9)
        self.frames_per_bracket.setValue(BRACKET_SIZE)
        self.frames_per_bracket.setToolTip("These files carry no capture times, so EstateLens can't tell "
                                           "where one photo's exposures end. Set how many shots each photo has; "
                                           "the folder is regrouped.")
        self.frames_per_bracket.valueChanged.connect(self.on_frames_per_bracket_changed)
        self.frames_label.setVisible(False)
        self.frames_per_bracket.setVisible(False)
        # Shown only when the chosen folder has no photos but folders inside it do.
        self.subfolder_box = QWidget()
        self.subfolder_box.setLayout(QVBoxLayout())
        self.subfolder_box.layout().setContentsMargins(0, 0, 0, 0)
        self.subfolder_label = field_label("")
        self.subfolder_label.setWordWrap(True)
        self.subfolder_box.layout().addWidget(self.subfolder_label)
        self.subfolder_buttons = []
        self.subfolder_box.setVisible(False)
        self.output_button = FolderCard(
            "Output folder", "folder-out", "Choose where to save",
            "Drop it here or click to browse",
            disabled_hint="Set after the input folder", describe=describe_output)
        self.output_label = self.output_button
        self.output_button.setEnabled(False)

        self.list = BracketList()
        self.list.setObjectName("BracketList")
        self.list.setAccessibleName("Photos")
        self.quality_summary = help_text("")
        self.quality_summary.setVisible(False)
        self.half_size = ToggleSwitch("Half size, for a quick look")
        self.half_size.setChecked(False)
        self.half_size.setToolTip("Use half resolution for a quick preview. Leave off for full-size output. "
                                  "Large photos use tiles when memory is low.")
        self.align = ToggleSwitch("Line up frames")
        self.align.setToolTip("Line up the exposures before merging, in case the camera moved slightly "
                              "between shots. Leave on unless shooting from a fixed tripod.")
        self.align.setChecked(True)
        self.straighten = ToggleSwitch("Straighten photos")
        self.straighten.setToolTip("Make walls and door frames vertical (TrueVertical). Skipped when the "
                                   "lines are unreliable or the result can't be verified; each row says which.")
        self.straighten.setChecked(True)
        self.brighten_rooms = ToggleSwitch("Brighten dark rooms")
        self.brighten_rooms.setToolTip("Lightens rooms that came out dark. Outdoor photos and rooms that are bright "
                                       "enough stay as they are. For the whole shoot, on the next Process.")
        self.replace_skies = ToggleSwitch("Replace skies")
        self.replace_skies.setChecked(True)
        self.replace_skies.setToolTip("Where real sky is present, replace it with the selected preset. "
                                      "The untouched version is kept as *_nosky.jpg.")
        self.web_export = ToggleSwitch("Save a web copy")
        self.web_export.setChecked(True)
        self.web_export.setToolTip("Also save a web-ready copy of each photo in a 'web' folder, "
                                   "with the camera details copied.")
        self.tone_sync = ToggleSwitch("Match photos in this shoot")
        self.tone_sync.setChecked(False)
        self.tone_sync.setToolTip("After all photos are processed, nudge the photos of this shoot toward "
                                  "a shared brightness and colour (interiors and exteriors separately, at "
                                  "least 3 of each). The version before is kept as *_untoned.jpg.")
        # With a photo selected these change only that photo; otherwise every photo on the next Process.
        self.controls = [
            Control("straighten", "angle", "Wall tilt", -10, 10, 0.1, lambda v: f"{v:.1f}°", 10,
                    "Turns this photo by the angle you choose. 0 leaves it as it was taken."),
            *(Control("crop", side, side.title(), 0, 40, 0.5, lambda v: f"{v:.1f}%", 10,
                      f"Cuts this much off the {side} of this photo. At least {MIN_KEPT}% of the width and height stays.")
              for side in ("left", "right", "top", "bottom")),
            Control("colour", "brightness", "Brightness", -LIMIT, LIMIT, 1, signed, ramp=("#050507", "#8A8F9C", "#FFFFFF"),
                    tip="Lighter or darker middle tones. White and black stay as they are."),
            Control("colour", "clahe_clip", "Contrast", *CONTRAST_RANGE, lambda v: f"{v:.1f}", SLIDER_SCALE,
                    "Local contrast."),
            Control("colour", "shadows", "Shadows", -LIMIT, LIMIT, 1, signed,
                    tip="Opens up or deepens only the dark parts."),
            Control("colour", "warmth", "Warmth", -LIMIT, LIMIT, 1, signed, ramp=("#4D8DFF", "#D9DDE6", "#FF9D3C"),
                    tip="Right for warmer light, left for cooler."),
            Control("colour", "saturation", "Colour strength", *SATURATION_RANGE, lambda v: f"{v:.2f}", SLIDER_SCALE,
                    "How strong the colours are.", ("#8B909E", "#D98A6A", "#FF3D6E", "#8F5BFF", "#2F9DFF")),
            Control("export", "web_quality", "JPEG quality", 60, 100, 1, str,
                    tip="Higher looks cleaner and makes a larger file."),
            Choice("export", "web_size", "Web size (long side)",
                   ((2048, "2048 px", "Good for most property websites."), (1600, "1600 px", "Smaller and quicker to load."),
                    (0, "Full size", "As large as the finished photo."))),
            Removal("export", "keep_gps", "Remove GPS location", "Takes the place where the photo was taken out of the web copy.",
                    "Location will stay in the photo"),
        ]
        # What each page's switches go back to with Reset.
        self.switches = {"merge": ((self.align, True), (self.half_size, False)), "straighten": ((self.straighten, True),),
                         "colour": ((self.brighten_rooms, False),), "sky": ((self.replace_skies, True),), "match": ((self.tone_sync, False),),
                         "export": ((self.web_export, True),)}
        self.tools = {step: StepTools(step, BY_ID[step].name) for step in manual.ORDER if step in BY_ID}
        self.resets = {step: tools.reset for step, tools in self.tools.items()}
        for step in ("merge", "sky", "match"):
            button = self.resets[step] = AnimatedButton("Reset")
            button.setProperty("role", "tool")
            button.setFixedHeight(40)
            button.setToolTip("Put the settings on this page back to how the app starts with them.")
            button.setAccessibleName(f"{BY_ID[step].name}: Reset")
        self.run_buttons = {}
        for step in STEPS:
            button = self.run_buttons[step.id] = AnimatedButton("Run on this photo")
            button.setProperty("role", "tool")
            button.setFixedHeight(40)
            button.setCursor(Qt.PointingHandCursor)
            button.setFocusPolicy(Qt.TabFocus)
            button.setAccessibleName(f"{step.name}: Run on this photo")
            button.setToolTip(
                "Check this photo's files again." if step.id == "check" else
                f"Do {step.name} again for the selected photo only, with the settings on screen, and then the steps "
                "after it that depend on it. The other photos stay as they are.")
            button.clicked.connect(lambda _on=False, name=step.id: self.run_on_photo(name))
        self.sliders = [control for control in self.controls if isinstance(control, Control)]
        by_name = {control.name: control for control in self.controls}
        self.web_size, self.web_quality, self.keep_gps = (
            by_name[name] for name in ("web_size", "web_quality", "keep_gps"))
        self.angle, self.contrast, self.saturation, self.brightness, self.warmth, self.shadows = (
            by_name[name].slider for name in ("angle", "clahe_clip", "saturation", "brightness", "warmth", "shadows"))
        self.crop = {control.name: control for control in self.sliders if control.step == "crop"}
        for side, control in self.crop.items():
            control.slider.setAccessibleName(f"Crop {side}")
            control.slider.setMinimumWidth(90)          # two of them share a row
        self.reset_crop_button = AnimatedButton("Reset crop")
        self.reset_crop_button.setProperty("role", "tool")
        self.reset_crop_button.setFixedHeight(36)
        self.reset_crop_button.setCursor(Qt.PointingHandCursor)
        self.reset_crop_button.setFocusPolicy(Qt.TabFocus)
        self.reset_crop_button.setToolTip("Show the whole photo again. The wall tilt stays as it is.")
        self.reset_crop_button.clicked.connect(self.reset_crop)
        # Which photos the sliders change, and the way back to the batch values.
        self.slider_scope = help_text("")
        self.edit_all_button = AnimatedButton("Edit all", variant="ghost")
        self.edit_all_button.setToolTip("Go back to the values used for every photo on the next Process.")
        self.edit_all_button.clicked.connect(self.edit_batch_values)
        self.suggestion_label = QLabel()
        self.suggestion_label.setWordWrap(True)
        self.suggestion_button = AnimatedButton("Apply", variant="primary")
        self.suggestion_button.setFixedHeight(34)
        self.suggestion_button.setToolTip("Set the sliders to the suggested values for the selected photo.")
        self.suggestion_button.clicked.connect(self.apply_suggestion)
        self.process_button = AnimatedButton("Process all", variant="primary", trailing=None)
        self.process_button.setObjectName("PrimaryButton")
        self.process_button.setFixedHeight(82)
        self.process_button.setToolTip("Merge, straighten and export every photo with the options of each step.")
        self.process_button.setEnabled(False)
        self.progress = ProgressBar()
        self.progress.setObjectName("MainProgress")
        self.progress.setFormat("%v / %m photos")
        self.progress.setTextVisible(False)        # the count is shown in progress_label beside it
        self.progress.setValue(0)
        self.progress_label = QLabel()
        self.progress_label.setObjectName("ProgressLabel")
        self.progress.changed.connect(lambda: self.progress_label.setText(self.progress.label_text()))
        # Elided, so a long message (an output path) can't push the window wider than the screen.
        self.status = ElidedLabel("Choose a folder of RAW, TIFF or JPEG photos", elide=Qt.ElideRight)
        self.status.setObjectName("StatusLabel")

        self.before_pane = ImagePane("The middle exposure appears here")
        self.before_pane.setObjectName("PreviewImageLabel")
        self.before_pane.setAccessibleName("Before preview")
        self.after_pane = ImagePane("The processed photo appears here")
        self.zoom = Zoom(self.before_pane, self.after_pane)
        self.before_pane.zoom = self.after_pane.zoom = self.zoom
        self.zoom.requested.connect(self.request_detail)
        self.after_pane.setObjectName("PreviewImageLabel")
        self.after_pane.setAccessibleName("After preview")
        self.before_caption, self.after_caption = self.before_pane.caption, self.after_pane.caption
        self.after_column = self.after_pane             # hidden while a step shows only one picture
        self.zoom.corner = False                        # the size stands under the photos
        self.viewer = Viewer(self.before_pane, self.after_pane)
        self.preview_status = Message()
        self.preview_status.setObjectName("PreviewCaptionLabel")
        self.sky_button = AnimatedButton("Preview sky")
        self.sky_button.setToolTip("Try the chosen sky on this photo, or see why its sky is left alone. "
                                   "The saved photo does not change.")
        self.sky_button.setEnabled(False)
        self.choose_sky_button = AnimatedButton("Use my own…")
        self.choose_sky_button.setToolTip("Add your own sky photo to the skies above and choose it for the next run.")
        self.choose_sky_button.setEnabled(False)
        self.save_sky_button = AnimatedButton("Save version")
        self.save_sky_button.setToolTip("Save the previewed sky version as a new full-size file. "
                                        "Existing photos are never overwritten.")
        self.save_sky_button.setEnabled(False)
        self.window_sky_button = AnimatedButton("Try window sky")     # indoor photos only
        self.window_sky_button.setToolTip("Try the chosen sky behind the window glass of this room. "
                                          "Nothing is saved until you press Save version.")
        self.window_sky_button.hide()
        self.photo_button = AnimatedButton("Back to photo")
        self.photo_button.setToolTip("Leave the sky preview and show the saved photo again.")
        self.photo_button.setEnabled(False)
        # The tools beside the photo list.
        self.move_button = ToolButton("Move", "tool_move", "Drag a zoomed photo with the mouse", checkable=True)
        self.move_button.setChecked(True)
        self.move_button.toggled.connect(lambda on: setattr(self.zoom, "pan", on))
        self.zoom_in_button = ToolButton("Zoom +", "tool_zoom_in", "Zoom in")
        self.zoom_in_button.clicked.connect(lambda: self.zoom_by(1.25))
        self.zoom_out_button = ToolButton("Zoom −", "tool_zoom_out", "Zoom out")
        self.zoom_out_button.clicked.connect(lambda: self.zoom_by(0.8))
        self.fit_button = ToolButton("Fit", "tool_fit", "Show the whole photo")
        self.fit_button.clicked.connect(lambda: self.zoom_by(0))
        self.view_buttons, views = {}, QButtonGroup(self)
        for view, name, tip in (("both", "Both", "Before and after beside each other; landscape photos one above the other"),
                                ("slide", "Slide", "One photo with a divider to drag"),
                                ("result", "Result", "Only the photo after the step")):
            button = self.view_buttons[view] = ToolButton(name, f"tool_{view}", tip, checkable=True)
            button.clicked.connect(lambda _on=False, view=view: self.viewer.set_view(view))
            views.addButton(button)
        self.view_buttons["both"].setChecked(True)
        self.whole_button = ToolButton("Original", "tool_original", "Show the middle exposure from the camera and the "
                                       "finished photo, in full resolution when zoomed", checkable=True)
        self.whole_button.setEnabled(False)
        self.whole_button.clicked.connect(self.show_whole)
        self.compare_button = ToolButton("Compare", "compare", "Open the selected photo's before and after in one "
                                         "frame, with a divider you move with the mouse")
        self.compare_button.setEnabled(False)
        self.light_button = ToolButton("Light", "tool_light", f"{LIGHT_NEEDS} Select one first.", ai=True)
        self.light_button.setEnabled(False)
        self.light_button.clicked.connect(self.open_room_light)
        for button in (self.sky_button, self.choose_sky_button, self.save_sky_button, self.photo_button,
                       self.window_sky_button):
            button.setProperty("role", "tool")
        for button in (self.input_button, self.output_button, self.process_button, self.sky_button,
                       self.choose_sky_button, self.save_sky_button, self.photo_button, self.compare_button,
                       self.window_sky_button):
            button.setCursor(Qt.PointingHandCursor)
            button.setFocusPolicy(Qt.TabFocus)    # focus ring for keyboard users only, not after a click

        self.sky_gallery = SkyGallery()             # the sky for the next run; Preview sky tries it on one photo
        self.sky_name = QLabel(sky_presets.name(self.sky_gallery.path()))
        self.sky_name.setObjectName("FactValue")
        self.sky_gallery.currentRowChanged.connect(self.on_sky_chosen)
        self.version_sky = None                     # the sky of the version being saved
        self._detail_told = None                    # the picture whose full resolution was said to be missing
        self._sky_next = None                       # (photo, sky) to preview once the running check has ended
        self.lighting = Slider()
        self.lighting.setRange(0, 100)
        self.lighting.setValue(LIGHTING)
        self.lighting.setAccessibleName("Match the light")
        self.lighting.setToolTip("Match foreground lighting for previews and the next batch")
        self.lighting_value = QLabel("40%")
        self.lighting_value.setObjectName("ValueLabel")
        self._lighting_timer = QTimer(self)
        self._lighting_timer.setSingleShot(True)
        self._lighting_timer.timeout.connect(self.refresh_lighting)
        self.lighting.valueChanged.connect(self.lighting_changed)
        self.night_look = ToggleSwitch("Night look")
        self.night_look.setToolTip("Darken a daytime photo to go with an evening or night sky. "
                                   "Only for Preview sky and Save version.")
        self.darkness = Slider()
        self.darkness.setRange(0, 100)
        self.darkness.setValue(100)
        self.darkness.setAccessibleName("Darkness")
        self.darkness.setToolTip("How far Night look darkens the photo. 0% leaves it as it is.")
        self.darkness_value = QLabel("100%")
        self.darkness_value.setObjectName("ValueLabel")
        self.night_look.toggled.connect(self.night_changed)
        self.darkness.valueChanged.connect(self.night_changed)
        self.scene_box = PickBox()                  # corrects the scene
        self.scene_box.setPlaceholderText("Not recognised yet")
        self.scene_box.setAccessibleName("Change the result")
        self.scene_box.setToolTip("Wrong room? Pick the right one; the sky and the web copy are made to match.")
        for label, text in SCENE_NAMES.items():
            self.scene_box.addItem(text, label)
        self.scene_box.setCurrentIndex(-1)
        self.scene_box.setEnabled(False)
        self.scene_box.activated.connect(self.on_scene_picked)
        self.follow_button = ToggleSwitch("Follow live")
        self.follow_button.setToolTip("Show the photo being processed now.")
        self.follow_button.setVisible(False)
        self.follow_button.clicked.connect(lambda on: self.follow_live() if on else self.stop_following())

        # --- layout: menu bar / tools, photos, viewer, module bar, module settings (see WorkPage) ----
        frames_row = QHBoxLayout()
        frames_row.addWidget(self.frames_label, 1)
        frames_row.addWidget(self.frames_per_bracket)
        self.photo_card = PhotoCard(self.list, self.follow_button, self.quality_summary, frames_row, self.subfolder_box)
        self.tool_column = ToolColumn(
            (self.move_button, self.zoom_in_button, self.zoom_out_button, self.fit_button),
            (*self.view_buttons.values(), self.whole_button, self.compare_button, self.light_button))
        self.strip = StepStrip(self.process_button)
        self.strip.picked.connect(self.pick_step)

        # Under the photos: size, message, progress.
        self.zoom_label, self.size_label, self.count_label = QLabel("Fit"), QLabel(), QLabel()
        for label in (self.zoom_label, self.size_label):
            label.setObjectName("StatText")
        self.count_label.setObjectName("CountLabel")
        self.status.setAlignment(Qt.AlignRight)
        self.progress.setFixedWidth(200)
        self.progress_label.hide()
        stat = QWidget()
        stat_row = QHBoxLayout(stat)
        stat_row.setContentsMargins(10, 0, 24, 0)
        stat_row.setSpacing(18)
        for part in (self.zoom_label, self.size_label):
            stat_row.addWidget(part)
        stat_row.addWidget(self.status, 1)
        for part in (self.progress, self.count_label):
            stat_row.addWidget(part)

        # Right: the selected step, with the controls that belong to it.
        self.panel = StepPanel(self.preview_status)
        page = {name: widget.layout() for name, widget in self.panel.pages.items()}
        page["merge"].addWidget(self.align)
        page["merge"].addWidget(self.half_size)
        page["match"].addWidget(self.tone_sync)
        page["scene"].addWidget(field_label("Change the result"))
        page["scene"].addWidget(self.scene_box)
        # EchoLearn's suggestion stands above the sliders it is about.
        self.suggestion_box = QFrame()
        self.suggestion_box.setObjectName("Suggestion")
        row = QHBoxLayout(self.suggestion_box)
        row.setContentsMargins(12, 8, 8, 8)
        row.addWidget(self.suggestion_label, 1)
        row.addWidget(self.suggestion_button)
        page["colour"].addWidget(self.suggestion_box)
        for step, tools in self.tools.items():
            page[step].setSpacing(6 if step == "colour" else 11)      # one more row than the others, still no scrolling
            tools.add_to(page[step])
            for control in self.controls:
                if control.step == step and control is not self.keep_gps:
                    control.add_to(page[step])
        page["straighten"].addWidget(self.straighten)
        page["straighten"].addWidget(divider())
        head = QHBoxLayout()
        head.addWidget(field_label("Crop"), 1)
        head.addWidget(self.reset_crop_button)
        page["straighten"].addLayout(head)
        for pair in (("left", "right"), ("top", "bottom")):
            row = QHBoxLayout()
            row.setSpacing(16)
            for side in pair:
                column = QVBoxLayout()
                self.crop[side].add_to(column)
                row.addLayout(column, 1)
            page["straighten"].addLayout(row)
        page["colour"].addWidget(self.brighten_rooms)
        page["export"].addWidget(self.web_export)
        self.keep_gps.add_to(page["export"])
        for step, run in self.run_buttons.items():
            self.panel.set_buttons(step, *((self.resets[step], run) if step in self.resets else (run,)))
        self.panel.scope.layout().addWidget(self.slider_scope)
        self.panel.scope.layout().addWidget(self.edit_all_button)
        sky = page["sky"]
        sky.setSpacing(8)
        sky.addWidget(self.sky_gallery)
        made = QLabel("The eleven library skies are AI-made.")
        made.setObjectName("FactName")
        made.setWordWrap(True)
        sky.addWidget(made)
        chosen = QHBoxLayout()
        label = QLabel("Chosen sky")
        label.setObjectName("FactName")
        chosen.addWidget(label)
        chosen.addStretch(1)
        chosen.addWidget(self.sky_name)
        sky.addLayout(chosen)
        for pair in ((self.sky_button, self.choose_sky_button), (self.photo_button, self.save_sky_button)):
            row = QHBoxLayout()
            row.setSpacing(8)
            for button in pair:
                row.addWidget(button, 1)
            sky.addLayout(row)
        sky.addWidget(self.window_sky_button)
        light = QHBoxLayout()
        light.addWidget(field_label("Match the light"))
        light.addStretch(1)
        light.addWidget(self.lighting_value)
        sky.addLayout(light)
        sky.addWidget(self.lighting)
        self.night_box, self.darkness_box = QWidget(), QWidget()        # for evening and night skies only
        night, dark = QVBoxLayout(self.night_box), QVBoxLayout(self.darkness_box)
        for box in (night, dark):
            box.setContentsMargins(0, 0, 0, 0)
            box.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(field_label("Darkness"))
        head.addStretch(1)
        head.addWidget(self.darkness_value)
        dark.addLayout(head)
        dark.addWidget(self.darkness)
        night.addWidget(self.night_look)
        night.addWidget(self.darkness_box)
        self.night_box.hide()
        self.darkness_box.hide()
        sky.addWidget(self.night_box)
        sky.addWidget(self.replace_skies)

        self.work = WorkPage(self.tool_column, self.photo_card, self.viewer, stat, self.strip, self.panel)
        self.strip.hovered.connect(lambda cell: self.work.tip.announce(cell.step, cell) if cell else self.work.tip.leave())
        self.strip.picked.connect(lambda _step: self.work.tip.leave())
        self._drawn = QTimer(self)                  # both panes often change together: look once
        self._drawn.setSingleShot(True)
        self._drawn.timeout.connect(self.refresh_readouts)
        for signal in (self.before_pane.changed, self.after_pane.changed, self.zoom.changed):
            signal.connect(lambda: self._drawn.start(0))

        # Until a folder is open, one page to choose it takes the place of the three columns.
        self.start_page = StartPage()
        self.start_page.button.clicked.connect(self.choose_input)
        self.start_page.folderChosen.connect(lambda folder: self.set_input(Path(folder)))
        self._recent_signals = RecentSignals()
        self._recent_signals.found.connect(self.start_page.show_shoots)
        self._recent_signals.picture.connect(self.start_page.show_picture)
        self._recent_asked = False
        self.scan_page = ScanPage()
        self.scan_page.cancel.clicked.connect(self.cancel_scan)
        self._scan_cancelled = False
        self.pages = QStackedWidget()
        self.pages.addWidget(self.start_page)
        self.pages.addWidget(self.work)
        self.pages.addWidget(self.scan_page)
        self.setCentralWidget(self.pages)
        # A short notice over the top of the photos when a run ends or something can't be done; it never blocks anything.
        self.toast = Toast(self.pages, T, lambda: self.work.photo_area() if self.pages.currentWidget() is self.work
                           else self.pages.rect(), self.viewer)
        self.build_folders_dialog()
        self.build_menus()
        self._run_started = None

        self.input_button.clicked.connect(self.choose_input)
        self.output_button.clicked.connect(self.choose_output)
        # Dropping a folder on a card does what choosing it in the dialog does.
        self.input_button.folderDropped.connect(lambda folder: self.set_input(Path(folder)))
        self.output_button.folderDropped.connect(self.use_output_folder)
        self.process_button.clicked.connect(self.process_or_cancel)
        for step, button in self.resets.items():
            button.clicked.connect(lambda _on=False, name=step: self.reset_step(name))
        for group in self.switches.values():
            for switch, _start in group:
                switch.toggled.connect(lambda _on: self.update_tools())
        self.sky_button.clicked.connect(self.preview_sky_selected)
        self.choose_sky_button.clicked.connect(self.choose_sky_selected)
        self.window_sky_button.clicked.connect(self.try_window_sky)
        self.save_sky_button.clicked.connect(self.save_sky_selected)
        self.photo_button.clicked.connect(self.show_photo_selected)
        self.compare_button.clicked.connect(lambda: self.open_compare(self._shown))
        self.list.itemDelegate().compareClicked.connect(self.open_compare)
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self.photo_menu)
        self.list.currentItemChanged.connect(self.on_list_selection)
        self.list.currentItemChanged.connect(self.on_pipeline_selection)
        self.web_export.toggled.connect(lambda _on: self.lock_controls())
        self.brighten_rooms.toggled.connect(lambda on: self._shoot["room"].update(brighten_rooms=on))
        for step, tools in self.tools.items():
            tools.auto.clicked.connect(lambda on, name=step: self.set_auto(name, on))
            tools.copy.clicked.connect(lambda _on=False, name=step: self.copy_to_all(name))
        for control in (self.web_size, self.keep_gps):
            control.on_change = lambda c=control: self.on_choice_changed(c)
        for control in self.sliders:
            control.slider.valueChanged.connect(lambda value, c=control: self.on_slider_changed(c, value))
            control.slider.sliderReleased.connect(self._post_timer.start)
            control.slider.sliderReleased.connect(lambda c=control: self.on_slider_released(c.slider))
        self.sync_sliders()
        self.refresh_pipeline_view()
        self.start_page.setFocus()          # no focus ring until the keyboard is used

    def showEvent(self, event):
        super().showEvent(event)
        dark_title_bar(self)
        if not self._recent_asked:
            self._recent_asked = True
            self._thumb_pool.start(RecentTask(scheduler.DEFAULT_DB, load_thumbnail, self._recent_signals))

    # --- menus and folders ----------------------------------------------------

    def build_folders_dialog(self):
        """The two folder cards; a folder can also be dropped on them."""
        self.folders_dialog = dialog = QDialog(self)
        dialog.setWindowTitle("Folders")
        dialog.setMinimumWidth(460)
        column = QVBoxLayout(dialog)
        column.setContentsMargins(18, 16, 18, 18)
        column.setSpacing(6)
        for name, card in (("Shoot", self.input_button), ("Finished photos", self.output_button)):
            column.addWidget(field_label(name))
            column.addWidget(card)
            column.addSpacing(8)
        close = AnimatedButton("Close")
        close.setProperty("role", "tool")
        close.clicked.connect(dialog.accept)
        column.addWidget(close, 0, Qt.AlignRight)

    def show_folders(self):
        dark_title_bar(self.folders_dialog)
        self.folders_dialog.open()

    def build_menus(self):
        bar = self.menuBar()

        def add(menu, text, slot, keys=None):
            action = QAction(text, self)
            action.triggered.connect(lambda _on=False: slot())
            if keys:
                action.setShortcut(keys)
            menu.addAction(action)
            return action
        file = bar.addMenu("File")
        self.open_action = add(file, "Open shoot folder…", self.choose_input, "Ctrl+O")
        self.output_action = add(file, "Choose output folder…", self.choose_output)
        self.restart_action = add(file, "Process from the start", self.start_batch)
        file.addSeparator()
        self.explore_action = add(file, "Show the shoot in File Explorer", lambda: self.explore(self.input_dir))
        self.explore_output_action = add(file, "Show the finished photos", lambda: self.explore(self.output_dir))
        file.addSeparator()
        self.close_action = add(file, "Close shoot", self.close_shoot)
        add(file, "Exit", self.close)
        add(bar.addMenu("Settings"), "Folders…", self.show_folders)
        self.module_menu = bar.addMenu("Modules")
        for step in STEPS:
            add(self.module_menu, step.name, lambda name=step.id: self.pick_step(name))
        self.module_menu.addSeparator()
        add(self.module_menu, "Room Light (AI)", self.open_room_light)
        self.view_menu = view = bar.addMenu("View")
        add(view, "Zoom in", self.zoom_in_button.click, "Ctrl++")
        add(view, "Zoom out", self.zoom_out_button.click, "Ctrl+-")
        add(view, "Fit", self.fit_button.click, "Ctrl+0")
        view.addSeparator()
        for button in (*self.view_buttons.values(), self.whole_button, self.compare_button):
            add(view, "Compare…" if button is self.compare_button else button.text(), button.click)
        add(bar.addMenu("Help"), "About EstateLens", self.show_about)
        file.aboutToShow.connect(self.update_menus)
        self.update_menus()

    def update_menus(self):
        shoot = self.input_dir is not None
        self.open_action.setEnabled(self.input_button.isEnabled())
        self.output_action.setEnabled(self.output_button.isEnabled())
        # After a stop the main button says Resume; this does every photo again, with the settings in the window.
        self.restart_action.setEnabled((self._cancelled_run or self._paused) and not self._busy and self.process_button.isEnabled())
        self.explore_action.setEnabled(shoot)
        self.explore_output_action.setEnabled(shoot and Path(self.output_dir).is_dir())
        self.close_action.setEnabled(shoot and self.can_leave())
        self.module_menu.setEnabled(shoot)
        self.view_menu.setEnabled(shoot)

    def explore(self, folder):
        if folder is not None and Path(folder).is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def show_about(self):
        box = QMessageBox(self)
        box.setWindowTitle("About EstateLens")
        logo = app_logo(round(64 * self.devicePixelRatioF()))
        logo.setDevicePixelRatio(self.devicePixelRatioF())
        box.setIconPixmap(logo)
        box.setText("EstateLens\n\nMerges exposures, straightens walls, sets "
                                "colour and replaces skies for whole folders of property photos. "
                                "Everything runs on this computer.\n\n"
                                "Scene recognition uses the Places365 ResNet18 by B. Zhou, A. Lapedriza, A. Khosla, "
                                "A. Oliva and A. Torralba (CC BY), changed: its answer layer is replaced by ours.\n\n"
                                "The photos our models were trained on are for research use only.")
        box.exec()

    def can_leave(self):
        """True if nothing is writing or reading files of this shoot."""
        return not self._busy and self._thread is None and self._sky_thread is None and self._post_thread is None \
            and not self._post_timer.isActive() and not self._post_queue

    def close_shoot(self):
        """Back to the start page. Finished files stay where they are."""
        if self.input_dir is None or not self.can_leave():
            return
        self.input_dir = self.output_dir = None
        self.list.clear()
        self.brackets, self.bracket_items = [], []
        self._manual, self._recovery, self._resuming = {}, None, None
        self._cancelled_run = self._paused = False
        self._run_one = self._match_next = None
        self.clear_previews()
        self.reset_quality()
        self.on_pipeline_reset()
        self.clear_subfolders()
        self.frames_label.setVisible(False)
        self.frames_per_bracket.setVisible(False)
        self.input_label.setText("")
        self.output_label.setText("")
        self.setWindowTitle("EstateLens")
        self.set_busy(False)
        self.pages.setCurrentIndex(0)
        self.start_page.setFocus()
        self._thumb_pool.start(RecentTask(scheduler.DEFAULT_DB, load_thumbnail, self._recent_signals))

    def dragEnterEvent(self, event):
        if self.input_button.isEnabled() and FolderCard._dropped_folder(event.mimeData()) is not None:
            event.acceptProposedAction()

    def dropEvent(self, event):
        folder = FolderCard._dropped_folder(event.mimeData())
        if folder is not None and self.input_button.isEnabled():
            event.acceptProposedAction()
            self.set_input(Path(folder))

    # --- tools ------------------------------------------------------------------

    def zoom_by(self, change):
        """Zoom the photos on screen around their middle; 0 shows them whole."""
        if change == 0:
            self.zoom.reset(self.zoom.sizes)
        elif self.zoom.sizes:
            view = self.before_pane if self.after_pane.isHidden() else self.after_pane
            self.zoom.zoom_to(view, self.zoom.factor * change)

    def update_backdrop(self):
        """Sky stands on the new sky in the photo on screen, Scene on the photo it is about, all else on the plain ground."""
        key, picture, look = None, None, SKY
        if self._step == "sky":
            sky = self.sky_on_screen()
            if sky is not None:
                key, picture = str(sky), lambda: sky_picture(sky)
        elif self._step == "scene":
            image = self.before_pane.picture() or self._thumbs.get(self._preview_wanted)
            if image is not None:
                key, picture, look = image.cacheKey(), lambda: image, PHOTO
        self.work.set_backdrop(key, picture, look)

    def sky_on_screen(self):
        """The new sky in the photo that is on screen, or None if it has its own sky."""
        index = self._preview_wanted
        if index is None or self.after_pane.picture() is None:
            return None
        if self._sky_display_index != index:
            return self._skies.get(index)               # the finished photo
        if self._sky_display_mode == "window":
            return self._window_sky
        made = self._sky_composite_cache.get(index)
        return made[1] if self._sky_display_mode == "composite" and made else None

    def note_sky(self, index, path):
        """Photo `index` was just made with sky `path`: remember it if that sky went in. Returns what to save of it."""
        record = self._pipeline.get(index)
        if record is None or path is None or not changed("sky", record["steps"]["sky"]):
            self._skies.pop(index, None)
            return {}
        self._skies[index] = path
        return {"sky_used": path.name if path in sky_presets.PRESETS else str(path)}

    def refresh_readouts(self):
        """The histogram, zoom and size of what is on screen now."""
        self.update_backdrop()                      # another photo may be on screen
        pane = self.after_pane if not self.after_pane.isHidden() and self.after_pane.picture() else self.before_pane
        self.panel.histogram.show_image(pane.picture())
        zoomed = bool(self.zoom.sizes) and self.zoom.factor > 1
        # Only this view has the real files on screen; the step pictures are smaller copies.
        whole = self.whole_button.isChecked()
        self.zoom_label.setText("Fit" if not zoomed else f"{self.zoom.percent(self.after_pane)}%" if whole
                                else f"{self.zoom.factor:.0%} of fit")
        for button in (self.move_button, self.zoom_out_button, self.fit_button):
            button.setEnabled(zoomed)
        self.zoom_in_button.setEnabled(bool(self.zoom.sizes) and self.zoom.factor < self.zoom.max_factor() - 1e-6)
        found = self._preview_cache.get(self._preview_wanted)
        size = found[2][1] if found else None
        if self._step in ("exposures", "check") and not whole:      # the camera files are on screen
            size = found[2][0] if found else self._raw_sizes.get(self._preview_wanted)
        self.size_label.setText("{} × {}".format(*size) if size else "")

    def photo_menu(self, pos):
        """Right click on a photo."""
        item = self.list.itemAt(pos)
        index = item.data(Qt.UserRole) if item is not None else None
        if index is None:
            return
        self.list.setCurrentItem(item)
        menu = QMenu(self)
        menu.setAttribute(Qt.WA_DeleteOnClose)
        menu.addAction("Compare…", lambda: self.open_compare(index)).setEnabled(index in self.results)
        self.add_scenes(menu.addMenu("Correct the scene"), index)
        menu.popup(self.list.viewport().mapToGlobal(pos))

    # --- folder selection and scanning ---------------------------------------

    def choose_input(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose a shoot folder")
        if folder:
            self.set_input(Path(folder))

    def set_input(self, folder):
        self.input_dir = folder
        self._early = {}
        self.scan_page.start(shoot_name(folder))
        self.pages.setCurrentWidget(self.scan_page)
        self.scan_page.setFocus()           # not on Cancel
        self.input_label.setText(str(folder))
        folder = Path(folder)
        self.setWindowTitle(f"{shoot_name(folder)} - EstateLens")
        self.output_dir = folder / "fused"
        self.output_label.setText(str(self.output_dir))
        self._folder_just_opened = True
        self.list.clear()
        self.brackets = []
        self.clear_previews()
        self.scan()

    def cancel_scan(self):
        """Back to the start page, as soon as the file being read is done."""
        if isinstance(self._worker, ScanWorker):
            self._scan_cancelled = self._worker.cancelled = True
            self.scan_page.cancel.setEnabled(False)
            self.scan_page.cancel.setText("Cancelling…")
        else:
            self.close_shoot()

    @Slot(int, object)
    def on_grouped(self, index, bracket):
        """The scan has all frames of one of the first photos: read their small pictures while it goes on."""
        generation, signals = self._thumb_generation, self._signals
        middle = bracket[len(bracket) // 2]["path"]
        self._frame_pool.start(lambda: signals.early.emit(generation, index, bracket, load_frames(bracket), raw_size(middle)))

    @Slot(int, int, object, object, object)
    def on_early_frames(self, generation, index, bracket, images, size):
        if generation == self._thumb_generation and self.pages.currentWidget() is self.scan_page:
            self._early[index] = bracket, images, size
            self.show_frames_found(TILES, {i: early[:2] for i, early in self._early.items()})

    def show_frames_found(self, places, read):
        """`read`: photo number -> (its bracket, the pictures of its frames). They stand from dark to bright."""
        self.scan_page.show_found([[image for image, _label in frame_labels(*read[i], None)] if i in read else None
                                   for i in range(places)])

    def show_scan(self):
        """The photos found, with their frames as they are read. The page closes by itself once the first ones are there."""
        if self.pages.currentWidget() is not self.scan_page:
            return
        first = range(min(TILES, len(self.brackets)))
        for i in first:
            self.request_frames(i)
        self.show_frames_found(len(first), {i: (self.brackets[i], self._frame_cache[i]) for i in first if i in self._frame_cache})
        if all(i in self._frame_cache for i in first) or not self._checks_left:
            self.pages.setCurrentWidget(self.work)
            self.list.setFocus()
            if self.bracket_items and self.list.currentItem() is None and self._preview_wanted is None:
                self.show_preview(0)    # its exposures, not an empty page; not selected, so the settings stay for all

    def scan(self):
        """(Re)group the input folder; keeps the chosen output folder."""
        self.list.clear()
        self.brackets = []
        self.clear_previews()
        self.reset_quality()
        self._recovery = None
        self._resuming = None
        self._manual = {}
        self._cancelled_run = self._paused = self._scan_cancelled = False
        self.clear_subfolders()
        self.status.setText("Scanning…")
        self.start_worker(ScanWorker(self.input_dir, self.frames_per_bracket.value()))

    def clear_subfolders(self):
        for button in self.subfolder_buttons:
            button.deleteLater()
        self.subfolder_buttons = []
        self.subfolder_box.setVisible(False)

    @Slot(object)
    def offer_subfolders(self, found):
        """The chosen folder has no photos itself: offer the ones inside it."""
        self.clear_subfolders()
        shown = found[:MAX_SUBFOLDERS]
        where = ", ".join(f"{count} in: {folder.name}" for folder, count in shown)
        more = f" and {len(found) - len(shown)} more" if len(found) > len(shown) else ""
        question = "Open that folder?" if len(found) == 1 else "Open one of them?"
        self.subfolder_label.setText(f"No photos here. Found {where}{more}. {question}")
        for folder, _count in shown:
            button = AnimatedButton(f"Open {folder.name}")
            button.clicked.connect(lambda _checked=False, folder=folder: self.set_input(folder))
            self.subfolder_box.layout().addWidget(button)
            self.subfolder_buttons.append(button)
        self.subfolder_box.setVisible(True)

    def on_frames_per_bracket_changed(self, _value):
        if self.input_dir is not None and not self._busy:
            self.scan()

    def choose_output(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose output folder")
        if folder:
            self.use_output_folder(folder)

    def use_output_folder(self, folder):
        """Use a chosen or dropped output folder, unless it is the input folder."""
        if self.input_dir is not None and same_folder(folder, self.input_dir):
            text = "The output folder can't be the input folder. Choose another one."
            self.say_not_done(text)
            return
        self.output_dir = Path(folder)
        self.output_label.setText(folder)

    @Slot(object, object, str)
    def on_scan_finished(self, brackets, warnings, error):
        if self._scan_cancelled:
            return                                  # on_thread_finished goes back to the start page
        self.brackets = brackets
        self.bracket_items = []
        self.list.clear()
        if error:
            self.add_item(f"Error: {error}", FAIL_COLOR)
        # No timestamps: nothing in the files marks bracket boundaries, so ask for the count.
        no_exif = any(w.startswith(NO_EXIF_WARNING) for w in warnings)
        self.frames_label.setVisible(no_exif)
        self.frames_per_bracket.setVisible(no_exif)
        for w in warnings:
            if w.startswith(DAMAGED_FILE):
                self.add_item(plain_warning(w), FAIL_COLOR)      # no ⚠ in front: drawn as a red error row
            else:
                self.add_item(f"⚠ {plain_warning(w)}", WARNING_COLOR)
        for i, bracket in enumerate(brackets, 1):
            exposures = ", ".join(describe_exposure(f, bracket) for f in bracket)
            # Tag the header and its file rows with the bracket index, so clicking
            # either one selects the same preview. Warning rows stay untagged.
            warning = f"  {JPEG_ONLY_WARNING}" if is_jpeg_only(bracket) else ""
            warning += "".join(f"  {w}" for w in bracket_warnings(bracket))
            title = "Single photo" if len(bracket) == 1 else f"Photo {i}"
            self.bracket_items.append(self.add_item(f"{title}  ({exposures}){warning}", index=i - 1))
            for f in bracket:
                self.add_item(f"      {f['path'].name}", index=i - 1).setHidden(True)   # shown in the Exposures step
            self.request_thumbnail(i - 1)
        self.photo_card.count.setText(str(len(brackets)) if brackets else "")
        self.progress.setVisible(bool(brackets))
        if self._recovery:                      # values set by hand in an earlier session
            self._manual = {i: self._recovery.manual(i) for i in self._recovery.rows}
        self.progress.setMaximum(max(len(brackets), 1))
        self.progress.ranged = bool(brackets)     # nothing found: no "0 / 1 brackets"
        self.progress.setValue(0)
        self.status.setText("Checking the photos…" if brackets else
                            self.subfolder_label.text() if self.subfolder_buttons else "Nothing to process.")
        for i, (early, images, size) in self._early.items():
            if i < len(brackets) and early == brackets[i]:
                self._frame_cache[i], self._raw_sizes[i] = images, size
        self._early = {}
        self.start_quality_checks()
        self.scan_page.show_count(len(brackets))
        self.show_scan()
        if self.bracket_items and self.list.currentItem() is None:
            self._pipeline_focus = 0            # the strip shows the first photo until one is picked
            self.refresh_pipeline_view()

    # --- quality gate ------------------------------------------------------------

    def reset_quality(self):
        self._quality_pool.clear()                # drops checks that haven't started
        self._quality_generation += 1
        self._quality, self._check_started = {}, {}
        self._checks_left = 0
        self.update_quality_summary()

    def start_quality_checks(self):
        self.reset_quality()
        self._checks_left = len(self.brackets)
        for i, bracket in enumerate(self.brackets):
            self._quality_pool.start(QualityTask(self._quality_generation, i, bracket, self._quality_signals))
        self.update_quality_summary()

    @Slot(int, int, object)
    def on_bracket_checked(self, generation, index, result):
        if generation != self._quality_generation:
            return                                # from a scan that has since been replaced
        self._quality[index] = flag_missing_exposure(result, len(self.brackets[index]),
                                                     [len(bracket) for bracket in self.brackets])
        self._checks_left -= 1
        again = self._check_started.pop(index, None) is not None
        self.show_quality_row(index)
        if index == self._preview_wanted and index not in self.results:
            self.render_step()
        if index == self._pipeline_focus:
            self.refresh_pipeline_view()
        self.update_quality_summary()
        if self._checks_left == 0:
            usable = len(self.processable())
            self.status.setText(f"{usable} photo{'' if usable == 1 else 's'} ready." if usable else "No photo can be processed.")
            if again:
                self.status.setText(f"Photo {index + 1} was checked again.")
            self.set_busy(self._busy)             # Process may be enabled now
            self.show_scan()
            self.offer_resume()

    def rejected(self, index):
        return self._quality.get(index, {}).get("verdict") == "reject"

    def processable(self):
        """Indices of the brackets Process works on: all but the rejected ones."""
        return [i for i in range(len(self.brackets)) if not self.rejected(i)]

    def show_quality_row(self, index):
        """Put the verdict on the bracket's row; a rejected one also says why it is skipped."""
        result, item = self._quality[index], self.bracket_items[index]
        reasons = plain_reasons(result)
        item.setData(QUALITY_ROLE, (result["verdict"], reasons))
        if self.rejected(index):
            item.setText(f"{item.text().split('  —')[0]}  — skipped: {reasons[0]}")
        elif "  — skipped: " in item.text():                # checked again, and now it is fine
            item.setText(item.text().split("  —")[0])

    def update_quality_summary(self):
        total, checked = len(self.brackets), len(self._quality)
        self.quality_summary.setVisible(bool(self._checks_left))
        if self._checks_left:
            self.quality_summary.setText(f"Checking {min(checked + 1, total)} of {total}…")
            return
        ok, warn, bad = (sum(r["verdict"] == v for r in self._quality.values()) for v in ("ok", "warn", "reject"))
        self.quality_summary.setText(f"{total} photo{'' if total == 1 else 's'}: {ok} OK, "
                                     f"{warn} warning{'' if warn == 1 else 's'}, {bad} rejected")

    def add_item(self, text, color=None, index=None):
        item = QListWidgetItem(text)
        if color is not None:
            item.setForeground(color)
        if index is not None:
            item.setData(Qt.UserRole, index)
        self.list.addItem(item)
        return item

    # --- processing ------------------------------------------------------------

    def process_or_cancel(self):
        if time.perf_counter() < self._ignore_clicks_until:
            return  # the second click of a double-click on Process must not cancel the run
        if self._busy:
            self._worker.cancel()
            self.process_button.setEnabled(False)
            for index in self._post_queue:              # waiting for an update: they stay as they were made
                self._manual[index] = manual.copy(self._applied[index][1])
            self._post_queue = []
            self.status.setText("Stopping after this photo." + ("" if self._refusing_one else " You can resume later."))
            return
        if self._paused or self._cancelled_run:
            self.resume_stopped()
            return
        self.start_batch()

    @Slot(object)
    def remember_run(self, saved):
        self._recovery = saved

    def ask_resume(self, saved):
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Unfinished run")
        dialog.setText(f"Last run stopped after {len(saved.done)} of {len(saved.rows)} photos.")
        dialog.setInformativeText("Resume continues with the settings saved with the last run.\n"
                                  "Start over processes every photo with the settings and output folder "
                                  "in the window now.")
        resume = dialog.addButton("Resume", QMessageBox.AcceptRole)
        restart = dialog.addButton("Start over", QMessageBox.DestructiveRole)
        dialog.setDefaultButton(resume)
        dialog.exec()
        if dialog.clickedButton() == resume:
            return "resume"
        if dialog.clickedButton() == restart:
            return "restart"
        return None

    def offer_resume(self):
        # Neither scanner nor quality worker can still be updating the list.
        if self._thread is not None or self._checks_left or self._close_pending:
            return
        just_opened, self._folder_just_opened = self._folder_just_opened, False
        if not self._recovery:
            return
        saved, self._recovery = self._recovery, None
        if saved.finished:
            self.show_finished(saved)
            return
        # A folder just opened: show the last run's settings before asking, so both answers are about
        # what is on screen. Later the window is left alone, as the user may have changed it since.
        if just_opened:
            self.show_saved_settings(saved)
        choice = self.ask_resume(saved)
        if not choice:
            self._cancelled_run = True
            self.update_count()                 # the button says Resume
            return
        self.frames_per_bracket.blockSignals(True)
        self.frames_per_bracket.setValue(saved.settings["frames_per_bracket"])
        self.frames_per_bracket.blockSignals(False)
        if choice == "restart":
            self.start_batch()
            return
        self.resume_batch(saved)

    def resume_batch(self, saved):
        if any(self.rejected(i) for i in saved.pending):
            self.status.setText("An unfinished photo failed the quality check. Check the source photos.")
            return
        self.show_saved_settings(saved)
        self.status.setText("")
        self.toast.show_message("Resuming with the settings saved with the last run.", "success")
        self.start_batch(saved)

    def resume_stopped(self):
        """Continue a run that the user stopped or that is waiting for memory, without asking or scanning again."""
        try:
            saved = desktop_jobs.match(desktop_jobs.lookup(self.input_dir), self.brackets)
        except Exception as e:
            self.status.setText(plain_error(e))
            return
        if saved and not saved.finished:
            self.resume_batch(saved)
        else:
            self.scan()                     # the photos or the saved run have changed: start from what is there

    def show_saved_settings(self, saved):
        """Put the settings and output folder of a saved run in the window."""
        options = saved.settings
        for switch, name in ((self.half_size, "half_size"), (self.align, "align"),
                             (self.straighten, "straighten"), (self.replace_skies, "replace_sky"),
                             (self.web_export, "web_export"), (self.tone_sync, "tone_sync")):
            switch.setChecked(options[name])
        preset = options.get("sky_preset")
        own = options.get("sky_file")
        try:
            if own:
                self.sky_gallery.add(own)
            elif preset:
                self.sky_gallery.select_path(sky_presets.FOLDER / preset)
        except ValueError:
            self.toast.show_message(f"The sky photo {Path(own).name} can't be found. "
                                    f"The next run uses {sky_presets.name(self.sky_gallery.path())}.", "warning", hold_ms=9000)
        self.lighting.setValue(round(options.get("lighting", .4) * 100))
        self._shoot = manual.shoot_values(options)
        self.brighten_rooms.setChecked(self._shoot["room"]["brighten_rooms"])
        self.sync_sliders()
        self.output_dir = Path(next(iter(saved.rows.values()))["output_path"]).parent
        self.output_label.setText(str(self.output_dir))

    def start_batch(self, saved=None):
        self._paused = False
        self._resuming = saved
        indices = saved.pending if saved else self.processable()
        if not indices and not saved:
            return
        self._refusing_one = False
        sky_path = self.batch_sky()
        self.status.setText("Checking the output folder…")
        self.progress.setMaximum(len(saved.rows) if saved else len(indices))
        self.progress.setValue(0)
        self.start_worker(FuseWorker(self.brackets, self.output_dir, self.fuse_settings(),
                                     *self.post_settings(), indices=indices,
                                     replace_sky=self.replace_skies.isChecked(),
                                     web_export=self.web_export.isChecked(),
                                     tone_sync=self.tone_sync.isChecked(), saved=saved,
                                     sky_path=sky_path, strength=self.lighting.value()/100,
                                     frames_per_bracket=self.frames_per_bracket.value(),
                                     previews=self.step_previews, shoot=manual.copy(self._shoot),
                                     by_hand=manual.copy_all(self._manual)))

    @Slot()
    def on_run_checked(self):
        """The run really starts: its outputs are about to be overwritten, so forget the old ones.
        Not before: if the output folder can't be used, the earlier results stay on screen."""
        if self._refusing_one:
            return
        for i in self._run_indices:
            item = self.bracket_items[i]
            item.setData(SCENE_ROLE, None)
            item.setText(item.text().split("  —")[0])
            item.setForeground(self.list.palette().text().color())
        self.clear_previews()
        if self._resuming:
            self.show_done(self._resuming)

    def show_finished(self, saved):
        """A shoot that was finished earlier: its photos are done, with the settings they were made with."""
        self.show_saved_settings(saved)
        self.progress.setMaximum(len(saved.rows))
        self.show_done(saved)
        self.list.setCurrentItem(None)          # so its slots run even if that photo was already selected
        self.list.setCurrentItem(self.bracket_items[min(saved.done)])
        n = len(saved.done)
        self.status.setText(run_summary(n, self.look_count()))
        self.status.setToolTip(f"Saved in {self.output_dir}")

    def save_previews(self, *indices):
        """Keep the step pictures of finished photos, so their before and after are there when the shoot is reopened."""
        for i in indices or list(self.results):
            record = self._pipeline.get(i)
            if i not in self.results or record is None or record.get("partial") \
                    or any(r["status"] in ("running", "waiting") for r in record["steps"].values()):
                continue
            try:
                self.step_previews.save(i, self.results[i][1], record["steps"])
            except OSError:
                pass                            # a full disk: the photo itself is finished

    def look_count(self):
        """How many finished photos the list marks with "Needs a look"."""
        rows = self.list.itemDelegate()
        return sum(rows.wants_a_look(self.list.indexFromItem(self.bracket_items[i])) for i in self.results)

    def show_done(self, saved):
        """Put the photos an earlier session finished back on their rows."""
        if saved:
            for i in sorted(saved.done):
                row = saved.rows[i]
                paths = json.loads(row["bracket_files"])
                settings = json.loads(row["settings"])
                self._results_half_size[i] = settings["actual_half"]
                self._verdicts[i] = {"exterior": True, "interior": False}.get(settings["group"])
                if settings["scene"]:
                    self.on_scene_ready(i, settings["scene"], settings.get("confidence") or 0.,
                                        settings.get("corrected", False))
                out = Path(row["output_path"])
                if settings.get("corrected"):       # saved by a version that took every correction at its word
                    self._verdicts[i] = self.verdict_after(settings["scene"], out)
                self.results[i] = (Path(paths[len(paths)//2]), out)
                self._auto[i] = manual.shoot_values(settings)
                self._auto[i]["room"].update(settings.get("own_room") or {})
                if settings.get("auto_angle") is not None:
                    self._turn[i] = settings["auto_angle"]
                self._applied[i] = self.values(i), manual.copy(self._manual.get(i))
                warnings = self._saved_rows[i] = plain_warning(row["warnings"] or "")
                if i not in self._pipeline:
                    steps, record = self.step_previews.load(i, out), new_pipeline_record(time.perf_counter())
                    if steps is not None and steps.keys() == record["steps"].keys():
                        self._pipeline[i] = {**record, "t1": record["t0"], "ok": True, "steps": steps}
                sky = settings.get("sky_used") or settings.get("sky_file") or settings.get("sky_preset")
                if sky and (existing_extra(aeroswap.nosky_path(out)).is_file()          # kept beside a replaced sky
                            or i in self._pipeline and changed("sky", self._pipeline[i]["steps"]["sky"])):
                    self._skies[i] = sky_presets.FOLDER / sky                           # a whole path stays what it is
                kept = f" · {settings['kept']}" if settings.get("kept") and not settings.get("corrected") else ""
                item = self.bracket_items[i]
                item.setText(f"{item.text().split('  —')[0]}  — ✓ {warnings}{out.name}{kept}")
                item.setForeground(OK_COLOR)
            self.progress.setValue(len(saved.done))
            self.update_count()
            if saved.done:
                self.show_preview(max(saved.done))

    @Slot(int)
    def on_problem_found(self, i):
        """An optional step failed: the photo is there, so the row turns amber, not red."""
        self._problems.add(i)
        item = self.bracket_items[i]
        item.setText(item.text().replace("  — ✓ ", "  — ⚠ ", 1))
        item.setForeground(WARNING_COLOR)

    @Slot(str)
    def on_run_stopped(self, reason):
        self._stop_reason = reason

    @Slot(int, object)
    def on_kept_ready(self, i, kept):
        self._fused_cache[i] = (self._fused_cache[i][0], kept)      # merged as before
    @Slot(int, object)
    def on_recognised(self, i, found):
        """The newly straightened photo was looked at again; keep the answer with its job."""
        self._recognised = found
        self.on_scene_ready(i, found["scene"], found["confidence"], found["corrected"])
        self.on_verdict_ready(i, found["verdict"])

    def take_recognised(self):
        """What a new look at the scene adds to the saved job, once."""
        found, self._recognised = self._recognised or {}, None
        return {k: found[k] for k in ("scene", "confidence", "corrected", "group") if k in found}

    @Slot(int, str, str)
    def on_output_redone(self, i, notes, straight=""):
        """A change by hand made this photo's later steps again: put what they did on its row."""
        item = self.bracket_items[i]
        if self._post_worker is not None and self._post_worker.start == "export":
            parts = item.text().split(f" · {UPDATING}")[0].split(" · ")
            item.setText(" · ".join(part for part in parts if not part.startswith("web ")) + notes)
            return
        if self._post_worker is not None and self._post_worker.start == "match":
            parts = item.text().split(f" · {UPDATING}")[0].split(" · ")
            item.setText(" · ".join(part for part in parts if not part.startswith("tone ")) + notes)
            return
        kept = [straight] if straight else [
            part for part in item.text().split(" · ") if part.startswith(STRAIGHTEN_WORDS)]
        if straight:
            self._straightened[i] = straight.startswith("straightened")
        warnings = "".join(f"⚠ {w} · " for w in self._run_warnings.get(i, [])) or self._saved_rows.get(i, "")
        item.setText(f"{item.text().split('  —')[0]}  — ✓ {warnings}{self.results[i][1].name}"
                     + "".join(f" · {part}" for part in kept[:1]) + notes)
        item.setForeground(OK_COLOR)
        self._problems.discard(i)

    def fuse_settings(self):
        return FuseSettings(self.half_size.isChecked(), self.align.isChecked(), self.straighten.isChecked())

    def post_settings(self, index=None):
        """(clahe_clip, saturation): photo `index`'s own values, or the shoot's."""
        colour = self.values(index)["colour"]
        return colour["clahe_clip"], colour["saturation"]

    def values(self, index=None):
        """Every value photo `index` is made with; for None, those of the whole shoot."""
        values = manual.effective(self._auto.get(index, self._shoot), self._manual.get(index))
        if values["room"]["brighten_rooms"]:        # a corrected scene can change what it does to the photo
            values["room"]["indoors"] = self._verdicts.get(index) is False
        return values

    def set_by_hand(self, index, step, name, value):
        """Change one value: of photo `index`, or of the whole shoot for None."""
        if index is None:
            self._shoot[step][name] = value
            self.update_tools()
            return
        own = self._manual.setdefault(index, {})
        own.setdefault(step, dict(self.values(index)[step]))[name] = value
        self._parked.pop((index, step), None)
        self.use_values(index)
        self.update_tools()                     # Auto is off now

    def use_values(self, index):
        """Photo `index` has other values: make it again soon, or keep them until it is processed."""
        if index in self.results:
            self.queue_post(index)
        else:
            self.save_values(index)             # used when it is processed, now or in a later session

    def step_values(self, index, step):
        """What a step of photo `index` uses, as the controls show it: an automatic angle as a number."""
        values = dict(self.values(index)[step])
        if step == "straighten" and values["angle"] is None:
            values["angle"] = max(-10.0, min(10.0, round(self._turn.get(index, 0.0), 1)))
        return values

    def set_auto(self, step, on):
        """Auto on: the app decides, and the values set by hand wait in case it is turned off again."""
        index, own = self._slider_target, self._manual.setdefault(self._slider_target, {})
        if on:
            self._parked[index, step] = own.pop(step, None)
        else:       # nothing set before: the same values as now, so the photo stays as it is
            own[step] = self._parked.pop((index, step), None) or dict(self.values(index)[step])
        self.values_replaced(index)

    def own_values(self, step):
        """True if Reset has values to take back: the photo's own, or the shoot's when no photo is selected."""
        index = self._slider_target
        if step not in self.tools:
            return False
        if index is None:
            return step in self._shoot and self._shoot[step] != manual.defaults()[step]
        return step in self._manual.get(index, {}) or bool(self._parked.get((index, step)))

    def can_reset(self, step):
        return (self.own_values(step) or any(switch.isChecked() != start for switch, start in self.switches[step])
                or step == "sky" and (self.sky_gallery.path() != sky_presets.DEFAULT or self.lighting.value() != LIGHTING))

    def reset_step(self, step):
        """Everything on a page back to how the app starts with it."""
        for switch, start in self.switches[step]:
            switch.setChecked(start)
        if step == "sky":
            self.sky_gallery.select_path(sky_presets.DEFAULT)
            self.lighting.setValue(LIGHTING)
            self.darkness.setValue(100)
        if self.own_values(step):
            index = self._slider_target
            if index is None:
                self._shoot[step] = manual.defaults()[step]
                self.sync_sliders()
            else:
                self._manual.get(index, {}).pop(step, None)
                self._parked.pop((index, step), None)
                self.values_replaced(index)
        self.update_tools()

    def reset_crop(self):
        """The selected photo in full again; its wall tilt, set by hand or automatic, stays."""
        index = self._slider_target
        if index is not None and self._manual.get(index, {}).pop("crop", None):
            self.values_replaced(index)

    def values_replaced(self, *indices):
        """Whole steps got other values, not one control: show them and use them."""
        for index in indices:
            self.use_values(index)
        self.end_quick_preview()
        self.sync_sliders()
        self._post_timer.start()

    def copy_to_all(self, step):
        """Give this step's values to every other photo that has different ones, after asking."""
        source = self._slider_target
        wanted = self.step_values(source, step)
        others = [i for i in range(len(self.brackets)) if i != source and not self.rejected(i)
                  and self.values(i)[step] != wanted]
        name = BY_ID[step].name
        if not others:
            self.status.setText(f"{name}: every other photo already has these values.")
            return
        if not self.ask_copy(name, len(others), sum(i in self.results for i in others)):
            return
        for i in others:
            self._manual.setdefault(i, {})[step] = dict(wanted)
            self._parked.pop((i, step), None)
        self.values_replaced(*others)

    def ask_copy(self, name, count, finished):
        """True if the user agrees to change `count` photos, `finished` of which are made again now."""
        photos = f"{count} photo{'' if count == 1 else 's'}"
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Copy to all")
        dialog.setText(f"Copy the {name} values to all photos? {photos} will change.")
        later = count - finished
        dialog.setInformativeText(
            (f"{finished} finished {'one is' if finished == 1 else 'ones are'} made again now. " if finished else "")
            + (f"{later} not processed yet will use the values when you process." if later else ""))
        copy = dialog.addButton(f"Change {photos}", QMessageBox.AcceptRole)
        dialog.setDefaultButton(dialog.addButton("Cancel", QMessageBox.RejectRole))
        dialog.exec()
        return dialog.clickedButton() == copy

    def update_tools(self):
        """Auto shows whether the photo has values of its own; the buttons are on when they'd do something."""
        index = self._slider_target
        free = index is not None and not self._busy and self._sky_thread is None
        for step, tools in self.tools.items():
            by_hand = step in self._manual.get(index, {})
            usable = free and (step != "export" or self.web_export.isChecked())
            tools.auto.setChecked(not by_hand)
            tools.auto.setEnabled(usable)
            tools.copy.setEnabled(usable and by_hand and len(self.brackets) > 1)
        for step, button in self.resets.items():
            button.setEnabled(not self._busy and self._sky_thread is None and self.can_reset(step))
        for step, button in self.run_buttons.items():
            button.setEnabled(self.can_run(step))
        self.reset_crop_button.setEnabled(free and bool(cut_words(self.values(index)["crop"])))

    def save_values(self, index, **more):
        """Keep the photo's manual values with its job, so Resume and Start over find them."""
        try:
            desktop_jobs.save_values(self.brackets[index], manual=self._manual.get(index) or {}, **more)
        except Exception as e:
            self.status.setText(f"The changed values could not be saved for later: {plain_error(e)}")

    @Slot(int)
    def on_bracket_started(self, i):
        self.status.setText(f"Processing photo {i + 1} of {len(self.brackets)}…")
        if self._refusing_one and not self.runs_new():
            return                          # its row keeps the finished result and says "Updating…"
        item = self.bracket_items[i]
        item.setText(f"{item.text().split('  —')[0]}  — working…")

    @Slot(object)
    def on_tone_done(self, notes):
        """Add each bracket's tone-matching result to its row; its files may have changed."""
        for i, note in notes.items():
            item = self.bracket_items[i]
            item.setText(f"{item.text()} · {note}")
            self._preview_cache.pop(i, None)
            if self._preview_worker is not None and self._preview_worker.index == i:
                self._preview_stale = True
        if self._preview_wanted in notes:
            self.show_preview(self._preview_wanted)

    @Slot(int, bool)
    def on_fused_size_mode(self, i, half_size):
        """Record the output resolution for the caption even if the switch changes later."""
        self._results_half_size[i] = half_size

    @Slot(int, object, object)
    def on_fused_ready(self, i, image, settings):
        # Cached under the REQUESTED settings, so slider changes reuse it instead of re-fusing.
        if image is not None:
            self._turn[i] = image.turn.angle
        if image is None:
            self._fused_cache.pop(i, None)
            return
        self._fused_cache[i] = (settings, image)
        self._fused_cache.move_to_end(i)
        while len(self._fused_cache) > FUSED_CACHE_SIZE:
            self._fused_cache.popitem(last=False)

    @Slot(int)
    def on_bracket_returned(self, i):
        """Started but not processed (paused or cancelled while waiting for memory): still to do."""
        if self._refusing_one:
            return                      # on_fuse_finished puts its finished row back
        item = self.bracket_items[i]
        item.setText(item.text().split("  —")[0])
        self._pipeline[i] = new_pipeline_record(None)
        self.set_pipeline_row(i)

    @Slot()
    def on_run_paused(self):
        self._paused = True

    @Slot(int, object)
    def on_verdict_ready(self, i, exterior):
        self._verdicts[i] = exterior

    def keep_adjusted_row(self, reason):
        """A slider change could not be applied: the photo is as it was, so its row stays as it was too."""
        i, text, colour, record = self._before_adjustment
        item = self.bracket_items[i]
        one, self._run_one = self._run_one, None
        if one and one["new"]:                  # nothing from before to go back to
            stopped = reason == "cancelled"
            item.setText(text if stopped else f"{text.split('  —')[0]}  — ✗ failed: {reason}")
            item.setForeground(colour if stopped else FAIL_COLOR)
            self.set_pipeline_row(i)
            self.refresh_pipeline_view()
            self.status.setText("")
            self.toast.show_message(f"Photo {i + 1}: {reason}", "warning")
            return
        if one:
            self._auto[i]["room"] = one["room"]
        item.setText(text)
        item.setForeground(colour)
        if record is None:
            self._pipeline.pop(i, None)
        else:
            self._pipeline[i] = record
        self.set_pipeline_row(i)
        self.refresh_pipeline_view()
        self.on_adjustment_failed(i, reason)
        self.end_quick_preview()

    def on_adjustment_failed(self, i, reason):
        """Say so on the row, and put the sliders back to what the photo was made with."""
        note = f"{NOT_APPLIED}: {reason}"
        item = self.bracket_items[i]
        item.setText(f"{item.text().split(f' · {NOT_APPLIED}')[0]} · {note}")
        if i in self._applied and i not in self._post_queue:
            self._manual[i] = manual.copy(self._applied[i][1])
        self.sync_sliders()
        self.status.setText("")
        self.toast.show_message(f"Photo {i + 1}: {note.rstrip('.')}. The saved photo is unchanged.", "warning")

    @Slot(int, bool, str, object, object)
    def on_bracket_done(self, i, ok, message, before_path, after_path):
        item = self.bracket_items[i]
        if not ok:
            self._fail_reasons.append(message)
            if self._refusing_one:
                return                  # the photo from before is still there: see keep_adjusted_row
        base = item.text().split("  —")[0]
        item.setText(f"{base}  — ✓ {message}" if ok else f"{base}  — ✗ failed: {message}")
        item.setForeground(OK_COLOR if ok else FAIL_COLOR)
        self.progress.partial = self.photos_in_progress(without=i)
        self.progress.setValue(self.progress.value() + 1)
        self._preview_cache.pop(i, None)  # the file on disk was just rewritten
        self._sky_cache.pop(i, None)
        self._sky_composite_cache.pop(i, None)
        if self._sky_display_index == i:
            self._sky_display_index = None
            self._sky_display_mode = None
        if ok:
            self.results[i] = (before_path, after_path)
            self._saved_rows.pop(i, None)
            head = message.split(Path(after_path).name)[0]
            self._run_warnings[i] = [part.strip("⚠ ") for part in head.split(" · ") if part.strip("⚠ ")]
            if not self._refusing_one or i not in self._auto:
                self._auto[i] = manual.copy(self._shoot)
            self._quick = None
            self._applied[i] = self.values(i), manual.copy(self._manual.get(i))    # what it was just made with
            sky = self.note_sky(i, self._worker.sky_path if self._worker is not None else None)
            if self._refusing_one and self.runs_new():
                self.save_new(i, message, **sky)
            elif self._refusing_one:
                self.save_values(i, auto_angle=self._turn.get(i), actual_half=self._results_half_size.get(i, False),
                                 **self.own_room(i), **self.take_recognised(), **sky)
            record = self._pipeline.get(i)
            if record is not None:
                self._straightened[i] = record["steps"]["straighten"]["note"].startswith("straightened")
            if i == self.selected_index():
                self.sync_sliders()
            # The user has gone on to another bracket: keep that one on screen.
            if i == self.selected_index() if self._refusing_one else self._follow_live or i == self._preview_wanted:
                self.show_preview(i)
        else:
            self._fused_cache.pop(i, None)
        self.update_count()
        self.update_sky_buttons()

    # --- contrast / saturation -----------------------------------------------------

    def sync_sliders(self):
        """Show the selected photo's values, or the shoot's if none is selected."""
        index = self.selected_index()
        self._slider_target = index if index is not None and index < len(self.bracket_items) else None
        values = self.values(self._slider_target)
        for control in self.controls:
            value = values[control.step][control.name]
            if value is None:                   # automatic: the angle that step chose
                value = self._turn.get(self._slider_target, 0.0)
            control.display(value)
        self.lock_controls()
        if self._slider_target is None:
            self.slider_scope.setText("All photos, next run")
        else:
            self.slider_scope.setText(f"Photo {self._slider_target + 1}")
        self.edit_all_button.setVisible(self._slider_target is not None)
        self.update_suggestion()

    def edit_batch_values(self):
        self.list.setCurrentItem(None)    # on_list_selection then shows the batch values

    def lock_controls(self):
        """The sliders are off while a run or a sky task works; an angle and a crop always belong to one photo."""
        free = not self._busy and self._sky_thread is None
        for control in self.controls:
            control.enable(free and (control.step not in ("straighten", "crop") or self._slider_target is not None)
                           and (control.step != "export" or self.web_export.isChecked()))
        self.update_tools()

    def on_slider_changed(self, control, value):
        # A mouse drag lands on any integer; snap to the step. setValue re-enters this
        # method with the snapped value, which then does the real work.
        slider, snapped = control.slider, round(value / control.snap) * control.snap
        if control.step == "crop":              # both sides together leave MIN_KEPT percent
            other = self.crop[{"left": "right", "right": "left", "top": "bottom", "bottom": "top"}[control.name]]
            snapped = min(snapped, round((100 - MIN_KEPT - other.value) * control.scale))
        if snapped != value:
            slider.setValue(snapped)
            return
        control.label.setText(control.show(control.value))
        # Recorded now, under the bracket being edited: the selection may change before the timer fires.
        self.set_by_hand(self._slider_target, control.step, control.name, control.value)
        self.quick_preview(control.step)
        self.update_suggestion_button()
        # While dragging, wait for sliderReleased. Keyboard, wheel and track clicks
        # never press the handle, so they only arrive here; the timer merges bursts.
        if not slider.isSliderDown():
            self._post_timer.start()
        self.update_sky_buttons()

    def on_choice_changed(self, control):
        """A size button or the GPS switch: there is nothing to drag, so the file is made right away."""
        self.set_by_hand(self._slider_target, control.step, control.name, control.value)
        self._post_timer.start()
        self.update_sky_buttons()

    def quick_preview(self, step):
        """Show the change at once on the small step pictures, until the full file is made."""
        index = self._slider_target
        step = "straighten" if step == "crop" else step         # they share a page and a picture
        if index not in self.results or self._step != step or self.whole_button.isChecked():
            return
        source = self.quick_source(index, step)
        if source is None:
            return                              # an earlier session's photo: no step pictures
        try:
            after = to_qimage(self.quick_result(index, step, to_array(source)))
        except Exception:
            return                              # the full update will say what is wrong
        self._quick = index, step
        if step == "straighten" and self.after_column.isHidden():       # unchanged until now: one picture was enough
            self.after_column.setVisible(True)
            self.before_caption.setText("Before")
            self.after_caption.setText("After")
            self.before_pane.set_image(source)
        self.after_pane.set_image(after)
        self.zoom.reset(((source.width(), source.height()), (after.width(), after.height())))
        self.preview_status.setText("Quick preview. The full photo follows when you let go.")

    def quick_source(self, index, step):
        if step == "colour":
            return self.step_previews.get(index, "base")
        if step == "export":
            return self.picture_after(index, "match") if self._pipeline.get(index) else None
        return self.step_previews.get(index, "merge") or self.step_previews.get(index, "read")

    def quick_result(self, index, step, image):
        if step == "colour":
            colour = self.values(index)["colour"]
            return enhance(adjust(image, colour["brightness"], colour["warmth"], colour["shadows"]),
                           colour["clahe_clip"], colour["saturation"])
        if step == "export":
            quality = self.values(index)["export"]["web_quality"]
            return cv2.imdecode(cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1],
                                cv2.IMREAD_COLOR)[:, :, ::-1].copy()
        cached = self._fused_cache.get(index)
        turn, values = cached[1].turn if cached else Turn(), self.values(index)
        angle = values["straighten"]["angle"]
        if angle is None:                       # only the crop was moved: the angle the step chose
            angle = self._turn.get(index, 0.0)
        return crop_photo(turn.by_hand(image, angle), None, values["crop"])[0]

    # --- EchoLearn ------------------------------------------------------------------

    def learned_sliders(self):
        """(slider, value range, echolearn param name) for each learnable slider."""
        return ((self.contrast, CONTRAST_RANGE, "clahe_clip"),
                (self.saturation, SATURATION_RANGE, "saturation"))

    @Slot(int, str, float, bool)
    def on_scene_ready(self, index, label, confidence=0., corrected=False):
        self._scene_types[index] = label
        self._scene_details.pop(index, None)
        if corrected:
            self._corrections[index] = label
        name = SCENE_NAMES.get(label, label) if corrected or label != "other" else "Other"
        text = f"{name} · corrected" if corrected else f"{name} {confidence:.0%}"
        item = self.bracket_items[index]
        item.setData(SCENE_ROLE, text)
        self.list.itemDelegate().sizeHintChanged.emit(self.list.indexFromItem(item))
        if self.selected_index() == index:
            self.update_suggestion()

    def scene_detail(self, index):
        """The more specific type beside the main one: "Bedroom 92%", or "" if it is unsure, does not fit the main
        type, or says the same. For the screen only: nothing else asks for it."""
        main = self._scene_types.get(index)
        if main is None or index not in self.results:
            return ""
        if index not in self._scene_details:
            self._scene_details[index] = scenesense.saved_detail(self.results[index][1], scheduler.DEFAULT_DB)
        found = detail_shown(main, self._scene_details[index])
        return f"{found[0].capitalize()} {found[1]:.0%}" if found and found[0] != main else ""

    def on_scene_picked(self, row):
        """The user says what the photo shows."""
        index, label = self._pipeline_focus, self.scene_box.itemData(row)
        if self.can_correct(index) and label != self._scene_types.get(index):
            self.list.setCurrentItem(self.bracket_items[index])
            self.correct_scene(index, label)
        self.update_sky_buttons()

    @staticmethod
    def verdict_after(correction, output):
        return aeroswap.verdict_of(*corrected_answer(correction, *network_answer(output)))

    def looks_like_room(self, index):
        """Set to Exterior by hand, but the network finds it more likely a room."""
        return self._corrections.get(index) == "exterior" and self._verdicts.get(index) is not True

    def can_correct(self, index):
        return index in self.results and self.can_leave()

    def add_scenes(self, menu, index):
        menu.setEnabled(self.can_correct(index))
        for label, text in SCENE_NAMES.items():
            menu.addAction(text, lambda _on=False, value=label: self.correct_scene(index, value))

    def correct_scene(self, index, label):
        worker = SceneCorrectionWorker(index, label, self.results[index], self.replace_skies.isChecked(),
                                       self.web_export.isChecked(),
                                       self.batch_sky() if label == "exterior" else self.sky_gallery.path(),
                                       self.lighting.value() / 100, previews=self.step_previews,
                                       web=manual.web_options(self.values(index)["export"]))
        worker.preview_ready.connect(self.on_step_preview)
        worker.step_changed.connect(self.on_correction_step)
        worker.redone.connect(self.on_correction_redone)
        self.start_sky_task(worker, worker.ready, self.on_scene_corrected, "Updating the scene…")

    @Slot(int, str, str, str)
    def on_correction_step(self, index, step, status, note):
        """Like on_step_changed, but the step already ran once: time it again from now."""
        record = self._pipeline.get(index)
        if record is not None:
            entry = record["steps"][step]
            if status == "running" or entry["status"] != "running":
                entry["t0"] = entry["secs"] = None
            self.on_step_changed(index, step, status, note)

    @Slot(int, bool, str)
    def on_correction_redone(self, index, ok, note):
        item = self.bracket_items[index]
        mark, colour = ("✓", OK_COLOR) if ok else ("⚠", WARNING_COLOR)
        item.setText(f"{item.text().split('  —')[0]}  — {mark} {self.results[index][1].name}{note}")
        item.setForeground(colour)

    @Slot(int, str, str)
    def on_scene_corrected(self, index, label, error):
        if error:
            self.status.setText(f"Scene correction failed: {error}")
            return
        self.on_scene_ready(index, label, corrected=True)
        self._verdicts[index] = self.verdict_after(label, self.results[index][1])
        if index in self._applied and self._applied[index][0]["room"] != self.values(index)["room"]:
            self.queue_post(index)                  # Brighten dark rooms: indoors and outdoors differ
        self._sky_cache.pop(index, None)
        self._sky_composite_cache.pop(index, None)
        self._preview_cache.pop(index, None)
        if self._preview_worker is not None and self._preview_worker.index == index:
            self._preview_stale = True
        sky = self.note_sky(index, self._skies.get(index) or self._sky_worker.sky_path)   # one that is there is kept
        if sky:
            self.save_values(index, **sky)
        if index == self.selected_index():
            self._sky_display_index = self._sky_display_mode = None
            self.show_preview(index)
        self.save_previews(index)
        if self.looks_like_room(index):
            self.say_not_done(ROOM_NOTICE, hold_ms=9000)
        self.status.setText(f"Scene corrected to {SCENE_NAMES[label]}.")

    def on_slider_released(self, slider):
        index = self._slider_target
        if index is None:
            return
        scene = self._scene_types.get(index)
        if scene is None:
            return
        for s, _range, param in self.learned_sliders():
            if s is slider:
                # Measured from the global default, the same base get_defaults adds to.
                echolearn.log_adjustment(scene, param, echolearn.GLOBAL_DEFAULTS[param],
                                         slider.value() / SLIDER_SCALE)
        self.update_suggestion()

    def suggested_values(self, index):
        """EchoLearn's (contrast, saturation) slider values for a bracket, clamped and snapped.

        None if the bracket isn't classified or nothing different from the defaults was learned.
        """
        scene = self._scene_types.get(index)
        if scene is None:
            return None
        learned = echolearn.get_defaults(scene)
        if learned == echolearn.GLOBAL_DEFAULTS:
            return None
        values = []
        for _slider, (low, high, step), param in self.learned_sliders():
            value = min(max(learned[param], low), high)
            values.append(round((low + round((value - low) / step) * step) * SLIDER_SCALE))
        return tuple(values)

    def update_suggestion(self):
        """Show EchoLearn's suggestion for the bracket being edited. It never moves the sliders."""
        index = self._slider_target
        self._suggestion = None if index is None else self.suggested_values(index)
        shown = self._suggestion is not None
        if shown:
            scene = self._scene_types[index]
            contrast, saturation = (v / SLIDER_SCALE for v in self._suggestion)
            self.suggestion_label.setText(f"Your usual for {SCENE_WORDS.get(scene, scene)}: contrast {contrast:.1f}, "
                                          f"colour {saturation:.2f}")
        self.suggestion_box.setVisible(shown)
        self.update_suggestion_button()

    def update_suggestion_button(self):
        """Apply is off while the sliders are locked, or when they already show the suggestion."""
        self.suggestion_button.setEnabled(
            self._suggestion is not None and self.contrast.isEnabled()
            and self._suggestion != (self.contrast.value(), self.saturation.value()))

    def apply_suggestion(self):
        """Set the sliders to the suggestion. Not logged: EchoLearn must not learn from itself."""
        if self._suggestion is None:
            return
        contrast, saturation = self._suggestion
        self.contrast.setValue(contrast)        # each goes through on_slider_changed, like a user's move
        self.saturation.setValue(saturation)

    def selected_index(self):
        item = self.list.currentItem()
        return None if item is None else item.data(Qt.UserRole)

    @Slot()
    def reprocess_selected(self):
        """The sliders have settled: rewrite the brackets they were moved for."""
        if not self._post_queue:
            self.status.setText("The new values are used on the next Process.")
            return
        self.run_post_queue()

    def queue_post(self, index):
        if index not in self._post_queue:
            self._post_queue.append(index)

    def run_post_queue(self):
        """Start on the next waiting bracket, unless something is still running or the sliders are moving."""
        if (self._post_queue and not self._busy and self._thread is None and self._post_thread is None
                and self._sky_thread is None and not self._post_timer.isActive()):
            self.reprocess(self._post_queue.pop(0))

    # --- run on this photo -----------------------------------------------------------

    def can_run(self, step):
        """Whether "Run on this photo" can do something on this page now."""
        index = self._slider_target
        if (index is None or index >= len(self.brackets) or self._busy or self._checks_left or self._thread is not None
                or self._sky_thread is not None or self._post_thread is not None):
            return False
        if step == "check":
            return True
        if self.rejected(index):
            return False
        if step == "match":
            return index in self.results and self.tone_sync.isChecked()
        if step == "export":
            return index in self.results and self.web_export.isChecked()
        return True

    def run_on_photo(self, step):
        """The button under each module: that step for the selected photo only, then what depends on it."""
        if not self.can_run(step):
            return
        index = self._slider_target
        if step == "check":
            self.check_again(index)
            return
        if index in self._post_queue:               # its moved sliders are used now
            self._post_queue.remove(index)
        if not self._post_queue:
            self._post_timer.stop()
        start, new = RUN_FROM[step], index not in self.results
        if new:
            start = "photo"                         # there is nothing yet that a later step could start from
        elif index in self._applied:
            moved = manual.first_change(self._applied[index][0], self.values(index))
            start = min((start, moved or start), key=RUN_ORDER.index)
        self._run_one = {"index": index, "new": new, "room": None}
        if not new:
            self._run_one["room"] = dict(self._auto[index]["room"])
            if start not in ("sky", "match", "export"):
                self._auto[index]["room"] = dict(self._shoot["room"])       # the switch as it is on the page now
        # Tone matching is undone by any earlier step. A stopped shoot is matched as a whole when it is resumed.
        if start not in ("match", "export") and self.tone_sync.isChecked() and not (self._cancelled_run or self._paused):
            self._match_next = index
        self.reprocess(index, start)

    def check_again(self, index):
        self._quality.pop(index, None)
        self._checks_left += 1
        self._check_started[index] = time.perf_counter()
        self._quality_pool.start(QualityTask(self._quality_generation, index, self.brackets[index], self._quality_signals))
        self.status.setText(f"Checking photo {index + 1}…")
        self.set_busy(self._busy)
        self.refresh_pipeline_view()

    def runs_new(self):
        """The photo that runs on its own was not processed before."""
        return self._run_one is not None and self._run_one["new"]

    def own_room(self, index):
        """The room values the photo was made with, if it ran on its own: the shoot's saved ones may differ."""
        return {"own_room": self._auto[index]["room"]} if self._run_one is not None else {}

    def save_new(self, index, message, **more):
        """A photo without a saved job was processed on its own: save it, so that it is there after a restart."""
        name, found = self.results[index][1].name, self.take_recognised()
        head, _, notes = message.partition(name)
        options = {**self._worker.options, "tone_sync": self.tone_sync.isChecked()}
        try:
            desktop_jobs.record_one(
                self.brackets, index, self.results[index][1], options, manual.copy(self._manual.get(index)),
                dict(group=found.get("group", tonesync.UNSURE_GROUP), scene=found.get("scene"),
                     actual_half=self._results_half_size.get(index, False), memory_note=None, warnings=head, error=None,
                     confidence=found.get("confidence"), corrected=found.get("corrected", False),
                     auto_angle=self._turn.get(index),
                     kept=" · ".join(part for part in notes.split(" · ") if part.startswith(KEPT))),
                **self.own_room(index), **more)
            if self._cancelled_run or self._paused:         # was this the last photo of a stopped run?
                saved = desktop_jobs.match(desktop_jobs.lookup(self.input_dir), self.brackets)
                if saved and saved.finished:
                    self._cancelled_run = self._paused = False
        except Exception as e:
            self.status.setText(f"Photo {index + 1} is finished, but could not be saved as done: {plain_error(e)}")

    def match_groups(self):
        """{photo: (its finished file, its ToneSync group)} for every finished photo."""
        names = {True: "exterior", False: "interior"}
        return {i: (Path(paths[1]), names.get(self._verdicts.get(i), tonesync.UNSURE_GROUP)) for i, paths in self.results.items()}

    def run_match_next(self):
        """Match the photo that just ran on its own, as the shoot was. True if that has started."""
        index, self._match_next = self._match_next, None
        if index in self._post_queue:           # changed again meanwhile: that comes first, then the match
            self._post_queue.remove(index)
            self._post_queue.insert(0, index)
            self._match_next = index
            return False
        if index is None or index not in self.results or self._close_pending or self._post_thread is not None \
                or not self.tone_sync.isChecked():
            return False
        self._run_one = {"index": index, "new": False, "room": dict(self._auto[index]["room"])}
        self.reprocess(index, "match")
        return True

    def show_totals(self):
        """The progress bar counts the shoot again after one photo had it for itself."""
        self.progress.setMaximum(max(len(self.processable()), 1))
        self.progress.setValue(len(self.results))

    def reprocess(self, index, start=None):
        """Make photo `index` again with its current values, from step `start` or else only from the first step
        that changed, if what that step starts from is still cached; otherwise the whole photo."""
        asked = start is not None
        if not asked:
            start = manual.first_change(self._applied[index][0], self.values(index)) if index in self._applied else "colour"
        if not asked and start == "export" and not self.web_export.isChecked():       # no web copy is wanted: only remember
            self._applied[index] = self.values(index), None
            start = None
        if start is None:                       # the slider went back to where it was
            self.end_quick_preview()
            self._applied[index] = self._applied[index][0], manual.copy(self._manual.get(index))
            self.save_values(index)
            if not self.run_match_next():
                self.run_post_queue()
            return
        if not asked and index in self._applied and self.values(index)["crop"] != self._applied[index][0]["crop"] \
                and self.tone_sync.isChecked() and not (self._cancelled_run or self._paused):
            self._match_next = index            # Match and Reset crop work on the photo as it is cut now
        item = self.bracket_items[index]
        record = self._pipeline.get(index)
        self._before_adjustment = (index, item.text(), item.foreground(), record)
        item.setText(f"{item.text().split(f' · {NOT_APPLIED}')[0]} · {UPDATING}")
        cached, settings = self._fused_cache.get(index), self.fuse_settings()
        if asked and cached is not None:        # only this step's own switch matters: Merge was not asked to run
            settings = replace(cached[0], straighten=settings.straighten if start == "straighten" else cached[0].straighten)
        if start in ("match", "export"):        # they need only the finished files
            cached = None, None
        elif start == "photo" or cached is None or cached[0] != settings or (start == "straighten" and cached[1].merged is None):
            reason = "no cached copy" if cached is None or cached[0] == settings else "options changed since it was processed"
            self.status.setText(f"Processing photo {index + 1}…" if start == "photo" else f"Processing photo {index + 1} again ({reason})…")
            made = index in self.results
            self._refusing_one = True
            self.progress.setMaximum(1)
            self.progress.setValue(0)
            self.start_worker(FuseWorker(self.brackets, Path(self.results[index][1]).parent if made else self.output_dir,
                                         self.fuse_settings(), *self.post_settings(index), indices=[index],
                                         replace_sky=self.replace_skies.isChecked(),
                                         web_export=self.web_export.isChecked(), track=False,
                                         sky_path=self.batch_sky(), strength=self.lighting.value()/100,
                                         frames_per_bracket=self.frames_per_bracket.value(),
                                         previews=self.step_previews, shoot=manual.copy(self._auto[index] if made else self._shoot),
                                         by_hand={index: manual.copy(self._manual.get(index))}))
            return
        if record is None:                              # finished in an earlier session: only what runs now is known
            record = {**new_pipeline_record(time.perf_counter()), "partial": True}
        self._pipeline[index] = record = deepcopy(record)       # the old one comes back if this fails
        for name in RUNS[start]:
            record["steps"][name] = {"status": "pending", "note": "", "t0": None, "secs": None}
        if start not in ("match", "export"):
            self._fused_cache.move_to_end(index)
        worker = PostWorker(index, start, cached[1], self.values(index), self.results[index][1],
                            source_path=self.results[index][0],
                            replace_sky=self.replace_skies.isChecked(),
                            web_export=self.web_export.isChecked(), exterior=self._verdicts.get(index, ASK),
                            sky_path=self.sky_gallery.path() if start in ("match", "export") else self.batch_sky(),
                            strength=self.lighting.value()/100,
                            previews=self.step_previews, photos=self.match_groups() if start == "match" else None)
        worker.step_changed.connect(self.on_correction_step)
        worker.preview_ready.connect(self.on_step_preview)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.kept_ready.connect(self.on_kept_ready)
        worker.recognised.connect(self.on_recognised)
        worker.redone.connect(self.on_output_redone)
        worker.done.connect(self.on_post_done)
        worker.finished.connect(thread.quit)
        thread.finished.connect(self.on_post_thread_finished)
        self._post_thread, self._post_worker = thread, worker
        self.process_button.setEnabled(False)
        self.update_sky_buttons()
        self.update_tools()
        self.refresh_pipeline_view()
        self.status.setText(f"Updating photo {index + 1}…")
        thread.start()

    @Slot(int, object, float, str)
    def on_post_done(self, index, after, seconds, error):
        self._sky_cache.pop(index, None)
        self._sky_composite_cache.pop(index, None)
        if self._sky_display_index == index:
            self._sky_display_index = None
            self._sky_display_mode = None
        if error:
            self._match_next = None
            self.keep_adjusted_row(error)
            return
        made, found = self._post_worker.values, self.take_recognised()
        if "sky" in RUNS[self._post_worker.start]:
            found = {**found, **self.note_sky(index, self._post_worker.sky_path)}
        record, earlier = self._pipeline.get(index), (self._before_adjustment or (None,) * 4)[3]
        if record is not None and earlier is not None:
            for name, report in record["steps"].items():
                if report["status"] == "pending" and earlier["steps"][name]["status"] != "pending":
                    record["steps"][name] = earlier["steps"][name]      # not needed this time: as it was
        if self.values(index) == made:
            self._applied[index] = made, manual.copy(self._manual.get(index))
            self.save_values(index, **self.own_room(index), **found)
        else:                                       # moved again meanwhile: still in the queue
            self._applied[index] = made, manual.difference(self._auto[index], made)
            if "sky_used" in found:
                self.save_values(index, sky_used=found["sky_used"])
        self.end_quick_preview()
        if self._post_worker.start == "straighten":     # cropped differently: read it again
            self._preview_cache.pop(index, None)
        if index in self._preview_cache and after is not None:
            before, _old_after, sizes = self._preview_cache[index]
            self._preview_cache[index] = (before, after, sizes)  # same pixels size, so sizes still hold
        self.save_previews(index)
        if index == self._preview_wanted:
            self.show_preview(index)
        self._run_one = None
        self.status.setText(f"Photo {index + 1} is updated." if self._post_worker.start == "match" else
                            f"Photo {index + 1} updated in {seconds:.1f} s.")

    @Slot()
    def on_post_thread_finished(self):
        ended(self._post_thread)
        self._post_thread = self._post_worker = None
        self.set_busy(self._busy)
        if self._close_pending:
            self.close()
            return
        self.refresh_pipeline_view()
        if not self.run_match_next():
            self.run_post_queue()

    # --- sky-mask review -------------------------------------------------------

    def sky_source(self, index):
        """The photo manual sky tools start from: the untouched _nosky copy if the sky was already replaced."""
        output = Path(self.results[index][1])
        nosky = existing_extra(aeroswap.nosky_path(output))
        return nosky if nosky.exists() else output

    def batch_sky(self):
        """The sky for photos the app finishes by itself: never an evening or night one, and never with Night look."""
        path = self.sky_gallery.path()
        if not sky_presets.by_hand_only(path):
            return path
        if self.replace_skies.isChecked():
            self.toast.show_message(f"{sky_presets.name(path)} is only for Preview sky and Save version. "
                                    f"{sky_presets.name(sky_presets.DEFAULT)} is used here instead.", "warning", hold_ms=9000)
        return sky_presets.DEFAULT

    def night_of(self, path):
        """How far Night look darkens the photo under this sky, 0-1."""
        if path != self.sky_gallery.path():         # another sky was chosen since: as it was previewed
            made = self._sky_composite_cache.get(self.selected_index())
            return made[4] if made and made[1] == path else 0.0
        usable = path is not None and sky_presets.type_of(path) == "blue-hour" and self.night_look.isChecked()
        return self.darkness.value() / 100 if usable else 0.0

    def night_changed(self, _value=None):
        self.darkness_value.setText(f"{self.darkness.value()}%")
        self.darkness_box.setVisible(self.night_look.isChecked())
        self._lighting_timer.start(220)
        self.update_sky_buttons()

    def update_sky_buttons(self):
        index = self.selected_index()
        ready = (index in self.results and index in self._preview_cache
                 and not self._busy and self._post_thread is None
                 and self._sky_thread is None and not self._post_timer.isActive())
        indoors = self._scene_types.get(index, "exterior") != "exterior"
        self.window_sky_button.setVisible(indoors or self.looks_like_room(index))
        self.window_sky_button.setEnabled(ready and index < len(self.brackets))
        window_shown = ready and self._sky_display_index == index and self._sky_display_mode == "window"
        ready = ready and self._corrections.get(index, "exterior") == "exterior"
        self.sky_button.setEnabled(ready)
        found = self._sky_cache.get(index)
        sky_found = found is not None and found.can_choose
        self.choose_sky_button.setEnabled(not self._busy and self._sky_thread is None)
        self.save_sky_button.setEnabled(
            window_shown or ready and sky_found and index in self._sky_composite_cache
            and self._sky_composite_cache[index][2] == self.lighting.value()
            and self._sky_composite_cache[index][4] == self.night_of(self._sky_composite_cache[index][1])
            and self._sky_display_index == index and self._sky_display_mode == "composite")
        self.photo_button.setEnabled(index is not None and self._sky_display_index == index)
        self.compare_button.setEnabled(self._shown in self.results)    # look only: the compare popup
        self.whole_button.setEnabled(self._shown in self.results)
        self.light_button.setEnabled(index in self.results)
        tip = ("Room Light (AI): drag light bulbs around the selected finished photo" if index in self.results else
               f"{LIGHT_NEEDS} {'Process this photo' if index is not None else 'Select one'} first.")
        if tip != self.light_button.toolTip():
            self.light_button.setToolTip(tip)
            self.light_button.setAccessibleName(tip)
        focus = self._pipeline_focus
        self.scene_box.setCurrentIndex(self.scene_box.findData(self._scene_types.get(focus)))
        self.scene_box.setEnabled(self.can_correct(focus))

    def start_sky_task(self, worker, result_signal, result_slot, message):
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        result_signal.connect(result_slot)
        worker.finished.connect(thread.quit)
        thread.finished.connect(self.on_sky_thread_finished)
        self._sky_thread, self._sky_worker = thread, worker
        self.set_busy(self._busy)
        self.preview_status.setText(message)
        thread.start()

    @Slot()
    def preview_sky_selected(self):
        index = self.selected_index()
        if (index not in self.results or self._busy or self._post_thread is not None
                or self._sky_thread is not None or self._post_timer.isActive()):
            return
        found = self._sky_cache.get(index)
        if found is not None:
            made = self._sky_composite_cache.get(index)
            path = self.sky_gallery.path()
            if found.can_choose and not (made and (*made[1:3], made[4]) == (path, self.lighting.value(), self.night_of(path))):
                self.preview_preset(self.sky_gallery.path())
            elif made:
                self.show_sky_composite(index)
            else:
                self.show_sky_result(index)
            return
        worker = SkyPreviewWorker(index, self.sky_source(index), self.sky_gallery.path(),
                                  self.lighting.value()/100,
                                  True if self.looks_like_room(index) else self._verdicts.get(index, ASK),
                                  self.night_of(self.sky_gallery.path()))
        self.start_sky_task(worker, worker.ready, self.on_sky_ready,
                            f"Checking for sky in photo {index + 1}… original photo unchanged.")

    @Slot(int, object, str)
    def on_sky_ready(self, index, preview, error):
        if error:
            if index == self.selected_index():
                self.leave_sky_preview()
                self.preview_status.setText(f"Preview: the check for sky failed. {error} {SAVED_AS_IT_WAS}")
                self.say_not_done(f"The check for sky failed. {error}")
            return
        self._sky_cache[index] = preview
        if preview.applied:
            self._sky_composite_cache[index] = (preview.preview, preview.sky_path, self.lighting.value(),
                                                 preview.warning, self._sky_worker.night)
        if index == self.selected_index():
            self.show_sky_result(index)
            path = self.sky_gallery.path()
            if preview.night and sky_presets.type_of(path) == "blue-hour":
                self._sky_next = index, path            # the one kind of sky a night photo can get

    def show_sky_result(self, index):
        """Replaced preview if real sky was found; otherwise what was detected and why it was skipped."""
        self.show_sky_step()
        preview = self._sky_cache[index]
        if preview.applied:
            self.show_sky_composite(index)
            return
        self.leave_sky_preview()
        if preview.overlay is not None:
            self.show_beside(preview.overlay)
            self.after_caption.setText("Pink = sky the app found")
            self._sky_display_index = index
            self._sky_display_mode = "mask"
        if preview.reason == aeroswap.TOO_DARK:
            self.preview_status.setText(f"Preview: {aeroswap.TOO_DARK}. {SAVED_AS_IT_WAS}")
            self.say_not_done(f"{aeroswap.TOO_DARK}.")
            self.update_sky_buttons()
            return
        choice = " You can still choose a blue-hour sky and press Preview sky." if preview.night else ""
        self.preview_status.setText(f"Preview: no new sky here, {preview.reason}. {SAVED_AS_IT_WAS}{choice}")
        self.say_not_done(sky_refusal(preview.reason, preview.sky_path)
                          + (" Set Scene to Exterior to replace it." if preview.verdict is None else ""))
        self.update_sky_buttons()

    @Slot()
    def try_window_sky(self):
        """Preview the chosen sky in the windows of an indoor photo. Only this button starts it."""
        index = self.selected_index()
        if not self.window_sky_button.isEnabled() or (
                self._scene_types.get(index, "exterior") == "exterior" and not self.looks_like_room(index)):
            return
        worker = WindowSkyWorker(index, self.sky_source(index), self.brackets[index], self.sky_gallery.path())
        self.start_sky_task(worker, worker.ready, self.on_window_sky_ready,
                            f"Looking for sky in the windows of photo {index + 1}… original photo unchanged.")

    @Slot(int, object, object, object, str)
    def on_window_sky_ready(self, index, image, sky_path, share, problem):
        if index != self.selected_index():
            return
        if image is None:
            self.leave_sky_preview()                         # an older try with another sky
            self.preview_status.setText(f"Preview: window sky not changed, {problem}. {SAVED_AS_IT_WAS}")
            self.say_not_done(f"Window sky not changed: {problem}.")
            return
        self.show_sky_step()
        self.show_beside(image)
        self.after_caption.setText("Preview, not saved")
        self._sky_display_index, self._sky_display_mode, self._window_sky = index, "window", sky_path
        self.status.setText("Window sky preview, not saved.")
        self.preview_status.setText(
            f"Preview: sky behind the window glass ({share:.0%} of the photo) replaced with {sky_presets.name(sky_path)}. "
            "Check the window frames and trees. Save version writes a new file; the original remains unchanged.")
        self.update_sky_buttons()

    def say_not_done(self, text, kind="warning", hold_ms=4200):
        """The answer to a pressed button, where it is seen: the panel's own note can be below its edge."""
        self.clear_status()
        self.toast.show_message(text, kind, hold_ms=hold_ms)

    def clear_status(self):
        """Take an old message off the line under the photos. What the app is doing now stays there."""
        if not (self._busy or self._post_thread is not None or self._checks_left or self._close_pending):
            self.status.setText("")

    def leave_sky_preview(self):
        """Another sky's preview must not stay on screen under a message that says a sky was refused."""
        index = self.selected_index()
        if self._sky_display_index == index and self._sky_display_mode in ("composite", "window"):
            self.show_photo_selected()

    def show_beside(self, image):
        """A sky preview next to the photo, also where Sky changed nothing and one picture was on screen."""
        self.zoom.reset(self.zoom.sizes)
        if not self.after_column.isVisibleTo(self):
            self.after_column.setVisible(True)
            self.before_caption.setText("Before")
        self.after_pane.set_image(image)

    def show_sky_step(self):
        """The manual sky preview is drawn in the Sky step: go there first."""
        if self._step != "sky" or self.whole_button.isChecked():
            self._sky_display_index = self._sky_display_mode = None
            self.whole_button.setChecked(False)
            self.pick_step("sky", by_user=False)

    def on_sky_chosen(self, _row):
        path = self.sky_gallery.path()
        self.sky_name.setText(sky_presets.name(path) if path else "")
        self.night_box.setVisible(path is not None and sky_presets.type_of(path) == "blue-hour")
        self.night_look.setChecked(sky_presets.night_look(path))
        self.update_tools()

    @Slot()
    def choose_sky_selected(self):
        """Add the user's own sky photo to the grid and choose it for the next run."""
        filename, _filter = QFileDialog.getOpenFileName(
            self, "Choose a replacement sky image", str(self.input_dir or Path.home()),
            "Images (*.jpg *.jpeg *.png)")
        if not filename:
            return
        try:
            self.sky_gallery.add(Path(filename))
        except ValueError:
            text = f"{Path(filename).name} can't be read. Choose another photo."
            self.preview_status.setText(text)
            self.say_not_done(text)

    def lighting_changed(self, value):
        self.lighting_value.setText(f"{value}%")
        self._lighting_timer.start(220)
        self.update_tools()
        if self._sky_display_mode != "window":              # the room's light stays as it is there
            self.save_sky_button.setEnabled(False)

    def refresh_lighting(self):
        index = self.selected_index()
        if index in self._sky_composite_cache and self._sky_display_index == index:
            _image, path, lighting, _warning, night = self._sky_composite_cache[index]
            if (lighting, night) == (self.lighting.value(), self.night_of(path)):
                self.update_sky_buttons()           # back to how it was previewed
            else:
                self.preview_preset(path)

    def preview_preset(self, path):
        index = self.selected_index()
        if not self.sky_button.isEnabled():
            return
        preview = self._sky_cache.get(index)
        if not preview or not preview.can_choose:
            self.preview_sky_selected()
            return
        if preview.night and sky_presets.type_of(path) != "blue-hour":
            self.leave_sky_preview()
            self.preview_status.setText(
                "Preview: this is a night or dusk photo, so only a blue-hour sky can be used. For your own sky photo, "
                f"put \"blue-hour\" in its file name. {SAVED_AS_IT_WAS}")
            self.say_not_done(f"{sky_presets.name(path) if path else 'This'} is a day sky and this is a night or dusk "
                              "photo. Choose a blue-hour sky.")
            return
        worker = SkyCompositeWorker(index, self.sky_source(index), path,
                                    preview.verdict, preview.probability, self.lighting.value()/100, self.night_of(path))
        self.start_sky_task(worker, worker.ready, self.on_sky_composite_ready,
                            "Building sky version preview… original photo unchanged.")

    @Slot(int, object, object, str, str)
    def on_sky_composite_ready(self, index, preview, sky_path, warning, error):
        if error:
            if index == self.selected_index():
                self.leave_sky_preview()
                name = sky_presets.name(sky_path) if sky_path else "this sky"
                self.preview_status.setText(f"Preview: {name} was not used. {error} {SAVED_AS_IT_WAS}")
                self.say_not_done(sky_refusal(error, sky_path))
            return
        self._sky_composite_cache[index] = (preview, sky_path, self.lighting.value(), warning, self._sky_worker.night)
        if index == self.selected_index():
            self.show_sky_composite(index)

    def show_sky_composite(self, index):
        image, sky_path, strength, warning, night = self._sky_composite_cache[index]
        if strength != self.lighting.value() or night != self.night_of(sky_path):
            self.preview_preset(sky_path)
            return
        self.show_sky_step()
        self.show_beside(image)
        self.after_caption.setText("Preview, not saved")
        self._sky_display_index = index
        self._sky_display_mode = "composite"
        self.status.setText("Sky preview, not saved.")
        coverage = self._sky_cache[index].coverage
        sky_name = sky_presets.name(sky_path) if sky_path else "a clear blue sky"
        self.preview_status.setText(
            (f"⚠ {warning}. " if warning else "") + f"Preview: AeroSwap found sky in {coverage:.0%} of the photo and replaced it with {sky_name}. "
            + (f"Night look darkened the photo ({night:.0%}). " if night and warning != aeroswap.ALREADY_NIGHT else "") +
            "Review the roofline and buildings carefully. Save version writes a new file; "
            "the original remains unchanged.")
        self.update_sky_buttons()

    @Slot()
    def save_sky_selected(self):
        index = self.selected_index()
        window = self._sky_display_mode == "window" and self.save_sky_button.isEnabled()
        if not window and (index not in self._sky_composite_cache or self._sky_display_index != index
                or self._sky_display_mode != "composite" or index not in self._sky_cache
                or not self._sky_cache[index].can_choose or self._busy or self._post_thread is not None
                or self._sky_thread is not None or self._post_timer.isActive()):
            return
        fused_path = self.results[index][1]
        suggested = fused_path.with_name(fused_path.stem + "_sky.jpg")
        filename, _filter = QFileDialog.getSaveFileName(
            self, "Save a separate sky version", str(suggested),
            "JPEG image (*.jpg *.jpeg);;PNG image (*.png)")
        if not filename:
            return
        output_path = Path(filename)
        if not output_path.suffix:
            output_path = output_path.with_suffix(".jpg")
        sky_path = self._window_sky if window else self._sky_composite_cache[index][1]   # None: the clear blue sky
        self.version_sky = sky_path
        source = self.sky_source(index)
        protected = {fused_path.resolve(), source.resolve()}
        if sky_path is not None:
            protected.add(sky_path.resolve())
        if output_path.resolve() in protected:
            self.preview_status.setText("Choose a new filename; existing outputs and input photos "
                                        "cannot be overwritten.")
            self.say_not_done("Choose a new filename: this one belongs to a photo that is already there.")
            return
        if window:
            worker = WindowSkyWorker(index, source, self.brackets[index], sky_path, output_path)
            self.start_sky_task(worker, worker.done, self.on_sky_saved,
                                f"Saving window sky version for photo {index + 1}…")
            return
        worker = SkySaveWorker(index, source, sky_path, self._sky_cache[index].verdict, output_path,
                               self.lighting.value()/100, self._sky_composite_cache[index][4])
        self.start_sky_task(worker, worker.done, self.on_sky_saved,
                            f"Saving sky version for photo {index + 1}…")

    @Slot(int, object, str)
    def on_sky_saved(self, index, output_path, error):
        if error:
            self.preview_status.setText(f"Sky version could not be saved: {error}")
            why = sky_refusal(error, self.version_sky) if "sky not replaced" in error.lower() else error
            self.say_not_done(f"The sky version could not be saved. {why}", "danger", hold_ms=9000)
            return
        self.preview_status.setText(
            f"Saved {Path(output_path).name}. The processed photo is unchanged.")
        self.clear_status()
        self.toast.show_message(f"Saved {Path(output_path).name}", "success")

    @Slot()
    def show_photo_selected(self):
        index = self.selected_index()
        if index in self._preview_cache:
            self.display_preview(index, *self._preview_cache[index])

    @Slot()
    def on_sky_thread_finished(self):
        ended(self._sky_thread)
        self._sky_thread = self._sky_worker = None
        self.set_busy(self._busy)
        wanted, self._sky_next = self._sky_next, None
        if wanted and not self._close_pending and wanted[0] == self.selected_index():
            self.preview_preset(wanted[1])
        if self._close_pending:
            self.close()
            return
        self.run_post_queue()

    # --- before/after preview --------------------------------------------------

    @Slot()
    def on_list_selection(self):
        self.sync_sliders()
        item = self.list.currentItem()
        if item is None:
            self.update_sky_buttons()
            return
        self.clear_status()
        index = item.data(Qt.UserRole)
        if index is not None:
            self._sky_display_index = None
            self._sky_display_mode = None
            self.show_preview(index)
        else:
            self._sky_display_index = None
            self._sky_display_mode = None
        self.update_sky_buttons()

    def request_detail(self):
        dialog = self._compare
        zoom = dialog.canvas.zoom if dialog else self.zoom
        index = dialog.index if dialog else self._shown
        if index not in self.results or (not dialog and not self.whole_button.isChecked()):
            return
        zoom.loading = True
        token, paths, signals = zoom.token, self.results[index], self._signals
        previews = self._preview_cache[index][:2] if dialog else None
        self._detail_pool.clear()
        self._detail_pool.start(lambda: load_detail(signals, token, paths, previews))

    @Slot(object, object, str)
    def on_detail_ready(self, token, images, error):
        zoom = self._compare.canvas.zoom if self._compare else self.zoom
        if token is not zoom.token:
            return
        zoom.loading = False
        if error:
            self.preview_status.setText(f"Full resolution unavailable: {error}")
            if self._detail_told is not token:              # every zoom step asks again
                self._detail_told = token
                self.say_not_done(f"Full resolution unavailable. {error}")
            return
        zoom.full = images
        for view in zoom.views:
            view.update()

    @Slot(int, int, object)
    def on_frames_ready(self, generation, index, images, size=None):
        if generation != self._thumb_generation:
            return
        self._frames_loading.discard(index)
        self._frame_cache[index] = images
        self._raw_sizes[index] = size
        while len(self._frame_cache) > 20:
            self._frame_cache.popitem(last=False)
        self.show_scan()
        if index == self._preview_wanted:
            self.render_step()

    def render_frames(self, index):
        """All exposures side by side. What the quality check says about them is in the panel's note."""
        self.preview_status.setText("")
        self.after_column.setVisible(False)
        self.after_pane.clear_image()
        self.show_frames(index)

    def show_frames(self, index):
        """Put the exposures in the left pane, loading them first if needed."""
        self.request_frames(index)
        if index in self._frame_cache:
            self._frame_cache.move_to_end(index)
            labelled = frame_labels(self.brackets[index], self._frame_cache[index], self._quality.get(index))
            self.before_pane.set_frames([(image, label.split(" · ")[0]) for image, label in labelled])
        else:
            self.before_pane.set_message("Loading…")

    def request_frames(self, index):
        if index in self._frame_cache or index in self._frames_loading or index >= len(self.brackets):
            return
        self._frames_loading.add(index)
        generation, bracket, signals = self._thumb_generation, self.brackets[index], self._signals
        middle = self.middle_frame(index)
        self._frame_pool.start(lambda: signals.frames.emit(generation, index, load_frames(bracket), raw_size(middle)))

    # --- one step of one photo ------------------------------------------------------

    def end_quick_preview(self):
        if self._quick is not None:
            self._quick = None
            self.render_step()

    def picture_after(self, index, step_id):
        """The saved preview of photo `index` after a step. None if the step ran but left no preview.
        A step that changed nothing shows the picture it was given."""
        record = self._pipeline.get(index)
        order = [name for name, _key in PICTURES]
        for name, key in reversed(PICTURES[:order.index(step_id) + 1]):
            image = self.step_previews.get(index, key) if key else None
            if image is not None:
                return image
            if record is None or any(changed(name, record["steps"][r]) for r in BY_ID[name].reports[-1:]):
                return None
        return self.step_previews.get(index, "read")         # a single photo has no merge

    def photo_facts(self, index):
        """Everything already known about photo `index`, for tell(). None without a photo."""
        if index is None or not 0 <= index < len(self.brackets):
            return None
        record, quality = self._pipeline.get(index), self._quality.get(index)
        if record is not None and record["t0"] is None:
            record = None                                    # queued
        bracket, photo = self.brackets[index], Photo()
        try:
            photo.frames = [(label, bracket[n]["path"].name) for n, label in
                            frame_labels(bracket, range(len(bracket)), quality)]
        except KeyError:
            photo.frames = [("Exposure", str(frame.get("path", ""))) for frame in bracket]
        if quality is not None:
            photo.quality = quality["verdict"], plain_reasons(quality)
            photo.ev_spread = quality["metrics"].get("ev_spread")
            photo.check_secs = quality.get("secs")
        photo.check_since = self._check_started.get(index)
        photo.steps = record["steps"] if record else None
        photo.earlier = index in self.results and (record is None or record.get("partial", False))
        photo.warnings = self._run_warnings.get(index, [])
        if index in self._applied:
            colour = self._applied[index][0]["colour"]
            photo.sliders = colour["clahe_clip"], colour["saturation"]
            photo.adjusted = [(name.title(), f"{colour[name]:+d}") for name in ("brightness", "warmth", "shadows")
                              if colour[name]]
        if index < len(self.bracket_items):
            photo.scene = self.bracket_items[index].data(SCENE_ROLE) or ""
            photo.detail = self.scene_detail(index)
        photo.outdoors = self._verdicts.get(index)
        angle = self.values(index)["straighten"]["angle"]
        photo.angle = self._turn.get(index, 0.0) if angle is None else angle
        photo.angle_known = angle is not None or index in self._turn
        photo.cut = cut_words(self.values(index)["crop"])
        if index in self.results:
            output = Path(self.results[index][1])
            web = datashield.web_path(output)
            photo.output, photo.web = output.name, web.name if web.is_file() else ""
            if photo.web:
                stat = web.stat()
                photo.web_facts = web_copy_facts(web, (stat.st_size, stat.st_mtime_ns))
            if index in self._preview_cache:
                photo.sizes = tuple("{} × {}".format(*size) for size in self._preview_cache[index][2])
        return photo

    def pick_step(self, step_id, by_user=True):
        """Show this step in the middle and on the right."""
        if by_user:
            self.clear_status()
        self._step, self._quick = step_id, None
        self._step_picked = self._step_picked or by_user
        self.whole_button.setChecked(False)
        self.strip.select(step_id)
        if self._sky_display_index is not None:
            self._sky_display_index = self._sky_display_mode = None
        self.refresh_pipeline_view()
        self.render_step()
        self.update_backdrop()
        self.update_sky_buttons()

    def show_whole(self, on):
        """The middle exposure beside the finished photo, instead of one step."""
        self._sky_display_index = self._sky_display_mode = None
        index = self._preview_wanted
        if on and index in self._preview_cache:
            self.display_preview(index, *self._preview_cache[index])
        else:
            self.render_step()
        self.update_sky_buttons()

    def render_step(self):
        """Draw the selected step of the photo on screen: before and after it."""
        index = self._preview_wanted
        if index is None or index >= len(self.brackets) or self.whole_button.isChecked():
            return
        if self._sky_display_index == index:
            return                                           # a manual sky preview is showing
        if self._quick == (index, self._step):
            return                                           # a slider's quick preview, until its file is made
        told = tell(self._step, self.photo_facts(index))
        step = BY_ID[self._step]
        self.zoom.reset()
        if step.id in ("exposures", "check"):
            self.render_frames(index)
            return
        after = self.picture_after(index, step.id) if told.status in ("done", "idle") else None
        missing = {"none": NOT_RUN, "earlier": NOT_KEPT, "failed": told.result, "running": "Working…",
                   "waiting": told.result}.get(told.status, NO_PREVIEW)
        if told.status == "earlier" and step.id == "export" and index in self._preview_cache:
            after = self._preview_cache[index][1]            # the finished photo itself is on disk
        if told.status == "earlier" and step.id == "scene" and index in self._preview_cache:
            after = self._preview_cache[index][1]            # what was recognised: any copy of the photo will do
        earlier = told.status == "earlier" and step.id in ("straighten", "colour")
        if earlier and index in self.results:                # no step pictures: the first and the finished photo
            missing = "Loading…"
            if index in self._preview_cache:
                after = self._preview_cache[index][1]
        self.preview_status.setText("")                      # the facts above it say how the step went
        unmatched = step.id == "match" and told.status == "idle"
        same = step.id in ("straighten", "sky") and told.status == "idle"     # two equal photos would look like a fault
        if step.id == "scene" or unmatched or same:              # nothing to compare: one picture
            self.after_column.setVisible(False)
            self.before_caption.setText(
                f"Not changed: {told.result[0].lower()}{told.result[1:]}" if same else
                "Not changed" + (", matching is off" if told.result == "Off" else "") if unmatched else
                {True: "Recognised as outdoors", False: "Recognised as indoors"}.get(self._verdicts.get(index), "Not sure"))
            self.after_pane.clear_image()
            if after is None:
                self.before_pane.set_message(missing)
            else:
                self.before_pane.set_image(after)
                self.zoom.reset(((after.width(), after.height()),) * 2)
            return
        self.after_column.setVisible(True)
        self.before_caption.setText("Before")
        self.after_caption.setText("Merged" if step.id == "merge" else "After")
        before = None
        if step.id == "merge" and len(self.brackets[index]) > 1:
            self.show_frames(index)
        elif (step.id == "export" or earlier) and index in self._preview_cache:      # the whole way: first and last
            before = self._preview_cache[index][0]
            self.before_caption.setText("From the camera")
            self.after_caption.setText("Finished")
            self.before_pane.set_image(before)
        else:
            order = [name for name, _key in PICTURES]
            ran = self._pipeline.get(index) is not None and told.status != "none"
            before = (None if not ran else self.step_previews.get(index, "read") if step.id == "merge"
                      else self.picture_after(index, order[order.index(step.id) - 1]))
            if before is None:
                self.before_pane.set_message(missing if earlier else NO_PREVIEW if ran or told.status == "earlier" else NOT_RUN)
            else:
                self.before_pane.set_image(before)
        if after is None:
            self.after_pane.set_message(missing)
        else:
            self.after_pane.set_image(after)
            first = before if before is not None else after
            self.zoom.reset(((first.width(), first.height()), (after.width(), after.height())))

    def size_caption(self, index, sizes):
        return describe_sizes(index, *sizes, self._results_half_size.get(index, False),
                              self._straightened.get(index), bool(cut_words(self.values(index)["crop"])))

    def show_preview(self, index):
        """Display bracket `index`, decoding it first if it is not cached yet."""
        self._preview_wanted = index
        self._preview_pending = None
        self.zoom.reset()
        if self._compare is None:
            self._detail_pool.clear()
        if index not in self.results:
            self._shown = None
            self.whole_button.setChecked(False)
            self.render_step()
            self.update_sky_buttons()
            return
        if index in self._preview_cache:
            self.display_preview(index, *self._preview_cache[index])
            return
        self.preview_status.setText(f"Loading preview for photo {index + 1}…")
        self.render_step()
        if self._preview_thread is not None:
            # A decode is already running and cannot be interrupted; queue this one.
            self._preview_pending = index
            return
        self.start_preview(index)

    def start_preview(self, index):
        before_path, after_path = self.results[index]
        self._preview_stale = False
        worker = PreviewWorker(index, before_path, after_path)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.ready.connect(self.on_preview_ready)
        worker.finished.connect(thread.quit)
        thread.finished.connect(self.on_preview_thread_finished)
        self._preview_thread, self._preview_worker = thread, worker
        thread.start()

    @Slot(int, object, object, object, str)
    def on_preview_ready(self, index, before, after, sizes, error):
        if index not in self.results or self._preview_stale:
            return
        if error:
            if index == self._preview_wanted:
                self._shown = None
                self.update_sky_buttons()
                if self.whole_button.isChecked():
                    self.before_pane.clear_image()
                    self.after_pane.clear_image()
                self.preview_status.setText(f"Preview failed: {error}")
                self.say_not_done(f"Preview failed. {error}")
            if self._compare is not None and self._compare.index == index:
                self._compare.set_message(f"The photos could not be loaded: {error}")
            return
        self._preview_cache[index] = (before, after, sizes)
        self.feed_compare(index)
        # A slow decode may land after the user clicked elsewhere; cache it either
        # way, but only paint it if it is still the bracket they are looking at.
        if index == self._preview_wanted:
            self.display_preview(index, before, after, sizes)
        self.update_sky_buttons()

    def display_preview(self, index, before, after, sizes):
        before_path, after_path = self.results[index]
        self._shown = index
        self._sky_display_index = None
        self._sky_display_mode = None
        self.refresh_pipeline_view()
        if not self.whole_button.isChecked():
            self.render_step()
            self.update_sky_buttons()
            return
        self.after_column.setVisible(True)
        self.zoom.reset(sizes)
        self.before_pane.set_image(before)
        self.after_pane.set_image(after)
        source = "single photo" if index < len(self.brackets) and len(self.brackets[index]) == 1 else "middle exposure"
        self.before_caption.setText("From the camera")
        self.after_caption.setText("Finished")
        # Real file dimensions, not the scaled-to-fit preview the panes are showing.
        first, final = (path.name.replace("_", "_\u200b").replace(".", ".\u200b") for path in (before_path, after_path))
        self.preview_status.setText(f"{first} ({source}) and {final}.\n{self.size_caption(index, sizes)}")
        self.update_sky_buttons()

    # --- compare popup (display only) -------------------------------------------

    @Slot(int)
    def open_compare(self, index):
        """Open the before/after comparison for a processed bracket."""
        if index is None or index not in self.results:
            self.status.setText("Process this photo first, then compare it.")
            return
        if self.selected_index() != index and 0 <= index < len(self.bracket_items):
            self.list.setCurrentItem(self.bracket_items[index])   # also starts its preview decode
        before_path, after_path = self.results[index]
        if self._compare is not None:
            self._compare.close()
        title = "Single photo" if index < len(self.brackets) and len(self.brackets[index]) == 1 else f"Photo {index+1}"
        dialog = CompareDialog(self, index, f"{title} · Before and after",
                               f"{before_path.name}  →  {after_path.name}", self._lined_up)
        dialog.finished.connect(lambda _r, d=dialog: self._forget_compare(d))
        self.zoom.reset(self.zoom.sizes)
        dialog.canvas.zoom.requested.connect(self.request_detail)
        self._compare = dialog
        if not self.feed_compare(index):
            if index not in self._preview_cache and self._preview_wanted != index:
                self.show_preview(index)
        dialog.open()

    def open_room_light(self):
        """Light bulbs to drag around the selected finished photo, in a window of their own."""
        index = self.selected_index()
        if index not in self.results:
            self.say_not_done("Room Light works on a finished photo. Choose one, or process this photo first.")
            return
        if not self.can_leave():
            self.say_not_done("Room Light can be opened when the app has finished working on the photos.")
            return
        dialog = RoomLightDialog(self, self.results[index][1], f"Photo {index + 1}")
        dialog.failed.connect(lambda why: self.say_not_done(why, "danger", hold_ms=9000))
        dialog.open()

    def feed_compare(self, index):
        """Give the open popup its photos if they are decoded. True if it now has them."""
        dialog = self._compare
        if dialog is None or dialog.index != index or index not in self._preview_cache:
            return False
        before, after, sizes = self._preview_cache[index]
        dialog.set_images(before, after, self.size_caption(index, sizes))
        dialog.canvas.zoom.reset((sizes[1],))
        return True

    def _forget_compare(self, dialog):
        if self._compare is dialog:
            dialog.canvas.zoom.reset()
            self._compare = None

    # --- pipeline view (display only) -------------------------------------------

    def set_pipeline_row(self, index):
        """Put bracket `index`'s step strip and current step on its list row."""
        if not 0 <= index < len(self.bracket_items):
            return
        record = self._pipeline.get(index)
        self.bracket_items[index].setData(STEPS_ROLE, pipeline_summary(record) if record else None)

    def refresh_pipeline_view(self):
        """Redraw the step strip and the details on the right for the photo they are about."""
        index = self._pipeline_focus
        photo = self.photo_facts(index)
        if photo is not None:
            self.request_thumbnail(index)
        live = self._run_active and index is not None and index == self._live_index
        again = next((worker for worker in (self._post_worker, self._sky_worker) if worker is not None), None)
        live = live or index is not None and getattr(again, "index", None) == index
        self.strip.show_photo(photo, live, live)
        self.panel.show_step(self._step, self.told_of_saved(index, self.strip.cells[self._step].told))
        self.panel.set_note(self.warnings_about(index))
        self.follow_button.setVisible(self._run_active and not self._refusing_one)
        self.follow_button.setChecked(self._follow_live)

    def told_of_saved(self, index, told):
        """The Sky facts are about the saved photo; the text under them can be about a preview. Say which is which."""
        if self._step != "sky" or index not in self.results:
            return told
        room = self.looks_like_room(index)
        facts = [("Saved photo", "Left alone, looks like a room" if room and value.startswith("Left alone") else
                  "Sky replaced" if value == "Replaced" else value, *more) if name in ("Sky", "Result")
                 else (name, value, *more) for name, value, *more in told.facts or [("Sky", told.result)]]
        return replace(told, facts=facts)

    def warnings_about(self, index):
        """What the photo's row and quality check warn about on the page that is open, in full."""
        if index is None or index >= len(self.bracket_items):
            return []
        quality = self._quality.get(index)
        reasons = plain_reasons(quality) if self._step == "check" and quality and quality["verdict"] != "ok" else []
        taken, dash, made = self.bracket_items[index].text().partition("  —")
        found = row_warnings(taken) if self._step == "exposures" else []        # how it was shot
        name = self.results[index][1].name if index in self.results else None   # "⚠ name.jpg" is not a warning
        found += [w for w in row_warnings("()" + dash + made) if w != name and self._step in warning_pages(w)] if made else []
        return list(dict.fromkeys([*reasons, *found]))

    def middle_frame(self, index):
        """The frame the worker uses as "before", or None if there is no file to show."""
        try:
            bracket = self.brackets[index]
            return Path(bracket[len(bracket) // 2]["path"])
        except (IndexError, KeyError, TypeError):
            return None

    def request_thumbnail(self, index):
        path = self.middle_frame(index)
        if (path is None or index in self._thumbs
                or index in self._thumb_failed or index in self._thumb_loading):
            return
        self._thumb_loading.add(index)
        self._thumb_pool.start(
            ThumbnailTask(self._thumb_generation, index, path, self._thumb_signals))

    @Slot(int, int, object, str)
    def on_thumbnail_ready(self, generation, index, image, _error):
        if generation != self._thumb_generation:
            return                                  # from a folder that has since been replaced
        self._thumb_loading.discard(index)
        if image is not None:
            image = image.scaled(360, 360, Qt.KeepAspectRatio, Qt.SmoothTransformation)    # one per photo stays in memory
            self._thumbs[index] = image
            if index < len(self.bracket_items):
                self.bracket_items[index].setData(THUMB_ROLE, QPixmap.fromImage(image))
        else:
            self._thumb_failed.add(index)
        self.show_scan()
        if index == self._pipeline_focus:
            self.refresh_pipeline_view()

    def on_pipeline_run_queued(self, indices):
        for i in indices:
            self._pipeline[i] = new_pipeline_record(None)   # queued: no start time yet
            self.set_pipeline_row(i)
        self._run_active = True
        self._run_started = time.perf_counter()        # for the "done in N s" notice only
        if self._refusing_one:                         # a slider move: stay on the step the user is on
            self.refresh_pipeline_view()
            return
        self._follow_live, self._step_picked = True, False
        self.refresh_pipeline_view()

    @Slot(int)
    def on_pipeline_started(self, index):
        self._pipeline[index] = new_pipeline_record(time.perf_counter())
        self._live_index = index
        if self._follow_live and not self._refusing_one:
            self.follow_photo(index)
        self.set_pipeline_row(index)
        self.refresh_pipeline_view()

    def photos_in_progress(self, without=None):
        """How far the photos being processed are, in photos: 3 of 9 modules done is a third of one."""
        running = [r for i, r in self._pipeline.items() if i in self._run_indices and i != without
                   and r["ok"] is None and r["t0"] is not None]
        return sum(modules_done(pipeline_summary(record)[0]) for record in running) / len(MODULES)

    @Slot(int, str, str, str)
    def on_step_changed(self, index, step, status, note):
        record = self._pipeline.get(index)
        if record is None:
            return
        if step == "straighten" and status == "done":
            note = straighten_note(note)                # same plain words the row uses
        update_pipeline_record(record, step, status, note, time.perf_counter())
        self.set_pipeline_row(index)
        if self._run_active:
            self.progress.set_partial(self.photos_in_progress())
            if status == "running" and not self._refusing_one:
                self.status.setText(f"Photo {index + 1}: {WORK_WORDS[step][0].lower()}{WORK_WORDS[step][1:]}")
        if index == self._pipeline_focus:
            shown = next((s.id for s in STEPS if step in s.reports), None)
            if status == "running" and self._run_active and self._follow_live and not self._step_picked \
                    and index == self._live_index and shown not in (None, self._step):
                self.pick_step(shown, by_user=False)            # walk along with the photo being processed
                return
            self.refresh_pipeline_view()
            if shown == self._step and status != "running":
                self.render_step()

    @Slot(int, str)
    def on_step_preview(self, index, _step):
        """A worker saved a new small copy of photo `index`."""
        if index == self._pipeline_focus:
            self.refresh_pipeline_view()
        if index == self._preview_wanted:
            self.render_step()

    @Slot(int, bool, str, object, object)
    def on_pipeline_bracket_done(self, index, ok, _message, _before, _after):
        record = self._pipeline.get(index)
        if record is not None:
            record["t1"], record["ok"] = time.perf_counter(), ok
        self.set_pipeline_row(index)
        if ok and index == self._pipeline_focus and self._run_active and not self._step_picked \
                and not self._refusing_one and record is not None:
            # Rest on the last step that changed the picture.
            self.pick_step("sky" if changed("sky", record["steps"]["sky"]) else "colour", by_user=False)
        if index == self._pipeline_focus:
            self.refresh_pipeline_view()

    @Slot()
    def on_pipeline_run_finished(self):
        self.progress.set_partial(0.0)
        self._run_active = False
        self._live_index = None
        for i, record in list(self._pipeline.items()):
            if record["t0"] is None:                  # never started (cancelled): forget it
                del self._pipeline[i]
                self.set_pipeline_row(i)
        self.save_previews(*self._run_indices)
        self.refresh_pipeline_view()

    @Slot()
    def on_pipeline_reset(self):
        """A new scan: bracket numbers now mean different photos."""
        self._pipeline = {}
        self.step_previews.clear()
        self._pipeline_focus = self._live_index = None
        self._thumbs, self._thumb_failed, self._thumb_loading = {}, set(), set()
        self._frame_cache.clear()
        self._raw_sizes = {}
        self._frames_loading.clear()
        self._run_warnings, self._saved_rows = {}, {}
        self._thumb_generation += 1
        self.refresh_pipeline_view()

    def on_pipeline_selection(self, current, _previous=None):
        index = None if current is None else current.data(Qt.UserRole)
        if index is None:
            return
        self._pipeline_focus = index
        self._follow_live = self._run_active and index == self._live_index
        self.refresh_pipeline_view()
        self.update_sky_buttons()

    def follow_photo(self, index):
        """Show the photo being processed, and mark it in the list."""
        if index != self.selected_index() and index < len(self.bracket_items):
            self.list.setCurrentItem(self.bracket_items[index])     # its slots show the photo
        else:
            self._pipeline_focus = index
            self.show_preview(index)

    def follow_live(self):
        self._follow_live = True
        self.follow_photo(self._live_index)
        self.refresh_pipeline_view()

    def stop_following(self):
        self._follow_live = False
        self.refresh_pipeline_view()

    def clear_previews(self):
        self._preview_stale = self._preview_thread is not None
        self.zoom.reset()
        self._shown = None
        self._frame_pool.clear()
        self._detail_pool.clear()
        self.results = {}
        self._preview_cache = {}
        self._fused_cache = OrderedDict()
        self._preview_wanted = self._preview_pending = None
        self._post_timer.stop()
        self._post_queue = []
        self._auto, self._turn, self._quick, self._parked = {}, {}, None, {}
        self._results_half_size = {}
        self._corrections = {}
        self._scene_types = {}
        self._scene_details = {}
        self._verdicts = {}
        self._straightened = {}
        self._applied = {}
        self._sky_cache = {}
        self._sky_composite_cache = {}
        self._skies = {}
        self._sky_display_index = None
        self._sky_display_mode = None
        self.before_pane.clear_image()
        self.after_pane.clear_image()
        self.after_column.setVisible(True)
        self.whole_button.setChecked(False)
        self.before_caption.setText("Before")
        self.after_caption.setText("After")
        self.preview_status.setText("")
        self.sync_sliders()
        self.update_sky_buttons()

    @Slot()
    def on_preview_thread_finished(self):
        ended(self._preview_thread)
        self._preview_thread = self._preview_worker = None
        pending, self._preview_pending = self._preview_pending, None
        if pending != self._preview_wanted or pending not in self.results:
            return
        if pending not in self._preview_cache:
            self.start_preview(pending)
        else:
            self.show_preview(pending)

    @Slot(int, int, bool)
    def on_fuse_finished(self, fused, failed, cancelled):
        if self._refusing_one and not fused:
            reasons = self._fail_reasons + [self._stop_reason, "cancelled" if cancelled else "the run stopped"]
            self._run_started = self._match_next = None
            self.keep_adjusted_row(next(reason for reason in reasons if reason))
            self.show_totals()
            return
        cancelled = cancelled and not self._refusing_one        # that one photo is finished
        skipped = 0 if self._refusing_one else len(self.brackets) - len(self.processable())
        problems, reason = len(self._problems), self._stop_reason
        left = len(self._run_indices) - fused - failed if reason else 0
        if self._resuming and not self._refusing_one:
            fused += len(self._resuming.done)
            self._resuming = None
        if not self._refusing_one:
            self._cancelled_run = cancelled
            self.update_count()
        if self._paused and not self._refusing_one:
            done = run_summary(fused, self.look_count(), failed)
            self.status.setText(f"{done}, {left} still to do.")
            self._run_started = None
            self.toast.show_message(PAUSED_FOR_MEMORY, "warning")
            return
        if not fused and not cancelled:
            reason = reason or (self._fail_reasons[0] if self._fail_reasons else "No photo could be used.")
        # The pop-up says how the run went. This line says only what the pop-up does not.
        look = self.look_count() if not (failed or problems or reason or self._refusing_one) or cancelled else 0
        self.status.setText((f"{look} need{'s' if look == 1 else ''} a look. " if look else "")
                            + (f"Saved in {self.output_dir}" if fused and not self._refusing_one else ""))
        if left and (fused or failed):
            for i in self._run_indices:
                item = self.bracket_items[i]
                if "  —" not in item.text():
                    item.setText(f"{item.text()}  — not processed: the run stopped")
        if not self._refusing_one and self._preview_wanted in self.results:
            self.list.setCurrentItem(self.bracket_items[self._preview_wanted])
        if self._refusing_one:
            self.show_totals()
            self._run_one = None
        self.update_count()
        self.show_run_toast(fused, failed, cancelled, skipped, problems, reason, left)

    # --- thread management -----------------------------------------------------

    def start_worker(self, worker):
        """Run a worker on a fresh QThread; the UI stays locked until it finishes."""
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(thread.quit)
        thread.finished.connect(self.on_thread_finished)

        if isinstance(worker, ScanWorker):
            worker.read.connect(self.scan_page.show_read)
            worker.grouped.connect(self.on_grouped)
            worker.recovery.connect(self.remember_run)
            worker.subfolders.connect(self.offer_subfolders)
            worker.finished.connect(self.on_pipeline_reset)
            worker.finished.connect(self.on_scan_finished)
        else:
            worker.bracket_started.connect(self.on_bracket_started)
            worker.fused_ready.connect(self.on_fused_ready)
            worker.fused_size_mode.connect(self.on_fused_size_mode)
            worker.tone_done.connect(self.on_tone_done)
            worker.bracket_done.connect(self.on_bracket_done)
            worker.scene_ready.connect(self.on_scene_ready)
            self._run_indices = list(worker.indices)
            self._problems, self._fail_reasons, self._stop_reason = set(), [], ""
            worker.run_checked.connect(self.on_run_checked)
            worker.problem_found.connect(self.on_problem_found)
            worker.stopped.connect(self.on_run_stopped)
            worker.paused.connect(self.on_run_paused)
            worker.returned.connect(self.on_bracket_returned)
            worker.verdict_ready.connect(self.on_verdict_ready)
            worker.recognised.connect(self.on_recognised)
            worker.finished.connect(self.on_fuse_finished)
            # Pipeline view only: these slots read the reports and change no state the run uses.
            worker.bracket_started.connect(self.on_pipeline_started)
            worker.step_changed.connect(self.on_step_changed)
            worker.preview_ready.connect(self.on_step_preview)
            worker.bracket_done.connect(self.on_pipeline_bracket_done)
            worker.finished.connect(self.on_pipeline_run_finished)
            self.on_pipeline_run_queued(worker.indices)
        worker.finished.connect(self.on_worker_finished)

        # Keep Python references, or the garbage collector deletes them mid-run.
        self._thread, self._worker = thread, worker
        self.set_busy(True, processing=isinstance(worker, FuseWorker))
        if isinstance(worker, FuseWorker):
            self._ignore_clicks_until = time.perf_counter() + RUN_CLICK_GUARD_S
        thread.start()

    @Slot()
    def on_worker_finished(self):
        self.set_busy(False)
        if self._close_pending:
            self.close()

    @Slot()
    def on_thread_finished(self):
        ended(self._thread)
        self._thread = self._worker = None
        if self._scan_cancelled:
            self._scan_cancelled = False
            self.close_shoot()
            return
        self.offer_resume()
        self.update_tools()
        if not self.run_match_next():
            self.run_post_queue()

    def update_count(self):
        total = len(self.brackets)
        self.count_label.setText(f"{len(self.results)} of {total} done" if total else "")
        ready = self.processable()
        self.process_button.setText(
            "Stop" if self._processing else "Resume" if self._paused or self._cancelled_run else
            "Process again" if ready and all(i in self.results for i in ready) else "Process all")

    def set_busy(self, busy, processing=False):
        self._busy, self._processing = busy, processing
        self.update_count()
        locked = busy or self._sky_thread is not None
        self.input_button.setEnabled(not locked)
        self.frames_per_bracket.setEnabled(not locked)
        self.output_button.setEnabled(not locked and self.input_dir is not None)
        if not busy:
            self.output_button.refresh()   # look only: the card's file count after a run
        self.half_size.setEnabled(not locked)
        self.align.setEnabled(not locked)
        self.straighten.setEnabled(not locked)
        self.brighten_rooms.setEnabled(not locked)
        self.replace_skies.setEnabled(not locked)
        self.sky_gallery.setEnabled(not locked)
        self.lighting.setEnabled(not locked)
        self.night_look.setEnabled(not locked)
        self.darkness.setEnabled(not locked)
        self.web_export.setEnabled(not locked)
        self.tone_sync.setEnabled(not locked)
        self.lock_controls()
        self.edit_all_button.setEnabled(not locked)
        self.update_suggestion_button()
        # A running post-processing pass is writing a JPEG that Process would overwrite.
        self.process_button.setEnabled(
            processing or (not locked and self._checks_left == 0 and bool(self.processable()) and self._post_thread is None))
        self.update_menus()
        self.update_sky_buttons()

    def show_run_toast(self, fused, failed, cancelled, skipped=0, problems=0, reason="", left=0):
        """Look only: a short corner notice saying how the run went. `fused` includes the `problems`."""
        started, self._run_started = self._run_started, None
        took = f" in {time.perf_counter() - started:.0f} s" if started is not None else ""
        plural = "photo" if fused == 1 else "photos"
        if cancelled:
            text, kind = f"Cancelled · {fused} {plural} finished{took}. You can resume later.", "warning"
        elif not fused or reason:
            text = (f"Stopped: {reason} {run_summary(fused, self.look_count(), failed)}"
                    + (f", {left} not processed" if left else "") if fused else f"Nothing was processed: {reason}")
            self.toast.show_message(text, "danger", hold_ms=9000)
            return
        elif failed or problems:
            text, kind = f"{run_summary(fused, self.look_count(), failed)}{took and ',' + took}", "warning"
        else:
            text, kind = f"{fused} {plural} processed{took}", "success"
        if skipped:
            text += f" · {skipped} rejected, skipped"
        self.toast.show_message(text, kind)

    def confirm_stop(self):
        """Ask before closing ends a run. True means stop and close."""
        answer = QMessageBox.question(
            self, "EstateLens", "Stop processing and close?\n\nThe current photo will be finished. "
            "Finished photos will be kept. You can resume later.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        return answer == QMessageBox.Yes

    def closeEvent(self, event):
        if self._busy and isinstance(self._worker, FuseWorker) and not self._close_pending:
            if not self.confirm_stop():
                event.ignore()
                return
            # The run may have ended while the question was open; the checks below look again.
        self._post_timer.stop()
        self._post_queue = []
        if self._sky_thread is not None:
            self._close_pending = True
            self.status.setText("Closing after sky preview finishes…")
            event.ignore()
            return
        if self._post_thread is not None:
            # Let the JPEG finish writing rather than leave a truncated file; closes when done.
            self._close_pending = True
            event.ignore()
            return
        if self._busy:
            # Closing now would destroy a running QThread and crash. Cancel, and
            # close automatically once the current bracket finishes.
            if self._worker is not None and hasattr(self._worker, "cancel"):
                self._worker.cancel()
            self._close_pending = True
            self.status.setText("Closing after the current step finishes…")
            event.ignore()
            return
        if self._thread is not None:  # worker done, thread still winding down
            self._thread.quit()
            self._thread.wait()
        if self._preview_thread is not None:
            # quit() only ends the event loop; wait() is what blocks until a decode
            # in progress returns. Destroying a running QThread would crash.
            self._preview_pending = None
            self._preview_thread.quit()
            self._preview_thread.wait()
        self.zoom.reset()
        self._fused_cache.clear()
        for pool in (self._frame_pool, self._detail_pool, self._thumb_pool):
            pool.clear()
            pool.waitForDone()
        self.reset_quality()
        self._quality_pool.waitForDone()                 # at most two brackets still being checked
        QThreadPool.globalInstance().waitForDone(3000)   # the compare popup may still be lining up two photos
        self.step_previews.close()
        event.accept()


def run_app():
    if sys.platform == "win32":
        # Windows groups taskbar buttons by this ID. Without it the button is Python's, with Python's icon.
        import ctypes
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("RoomanAhmed.EstateLens")
        except (AttributeError, OSError):
            pass                                # only the taskbar icon depends on it
    app = QApplication(sys.argv)
    apply_theme(app)
    window = MainWindow()
    fade_window_in(window)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(run_app())