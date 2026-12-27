"""The Room Light window: drag light bulbs around a finished photo, then save it as a new version.

processing/room_light.py does the light and models/depth_net.py the depth; this file only shows them. The photo is
read and its depth found once, on a pool thread, and kept while the window is open. While something moves, a small
copy (PREVIEW_EDGE) is lit on the GUI thread, one frame per event-loop turn. When it rests, a sharper copy is lit on
the pool. Save version lights the file itself, also on the pool. The handles are drawn on top of the picture by the
canvas, so they can never be in a saved photo.
"""

import logging
from copy import deepcopy
from pathlib import Path
from threading import Lock

import cv2
from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from models import depth_net
from processing import room_light
from processing.room_light import MAX_BULBS, Bulb
from processing.sky_replace import read_rgb
from ui.manual_controls import Control
from ui.messages import is_low_memory, plain_error
from ui.motion import Toast
from ui.style import T, dark_title_bar
from ui.widgets import AiTag, AnimatedButton, ElidedLabel, divider, help_text

log = logging.getLogger(__name__)

PREVIEW_EDGE = 900                  # px: long side of the copy that is lit while the mouse moves
SHARP_EDGE = 2000                   # ... and of the one shown when it rests
SETTLE_MS = 150                     # a bulb or slider has rested when it has not moved for this long
STRONGEST = 8.0                     # Strength at 100%
FIRST = 0.3 * STRONGEST             # ... of the first bulb: 30%
PLACES = ((0.5, 0.35), (0.3, 0.5), (0.7, 0.5))      # where new bulbs appear
NOTE = "The light is added by software. It has no real shadows or reflections."
NO_DEPTH = "Room Light can't be used: its depth model is missing or damaged. Your photo has not changed."
NO_PHOTO = "Room Light can't read this finished photo. It may have been moved, deleted or damaged."

_one_depth = Lock()                 # a window closed too early may still be reading: never two networks at once


def to_image(rgb):
    height, width = rgb.shape[:2]
    return QImage(rgb.data, width, height, 3 * width, QImage.Format_RGB888).copy()


def copy_at(rgb, edge):
    scale = edge / max(rgb.shape[:2])
    return rgb if scale >= 1 else cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


# --- work on the pool --------------------------------------------------------------

class Signals(QObject):
    photo = Signal(object, object)          # preview copy, sharp copy
    shape = Signal(object)
    failed = Signal(str)
    sharp = Signal(int, object)             # version of the settings, QImage
    saved = Signal(object, str)             # path, or None and why


class Task(QRunnable):
    def __init__(self, work, *args):
        super().__init__()
        self.work, self.args = work, args

    def run(self):
        self.work(*self.args)


def read_room(path, signals, wanted):
    """The photo and its depth. `wanted()` is False once the window has closed."""
    with _one_depth:
        if not wanted():
            return
        try:
            rgb = read_rgb(path)
        except Exception as e:
            log.warning("Room Light, reading %s: %s", path, e)
            signals.failed.emit(NO_PHOTO)
            return
        try:
            signals.photo.emit(copy_at(rgb, PREVIEW_EDGE), copy_at(rgb, SHARP_EDGE))
            signals.shape.emit(room_light.Shape(rgb, depth_net.depth_map(rgb)))
        except Exception as e:                      # missing or broken weights, no memory...
            log.warning("Room Light, depth: %s: %s", type(e).__name__, e)
            signals.failed.emit(plain_error(e) if is_low_memory(e) else NO_DEPTH)


def make_sharp(signals, version, rgb, shape, bulbs, dark):
    try:
        signals.sharp.emit(version, to_image(room_light.relight(rgb, shape, bulbs, dark)))
    except Exception as e:                          # the small preview stays on screen
        log.warning("Room Light, sharp preview: %s", e)


def save(signals, path, shape, bulbs, dark):
    try:
        signals.saved.emit(room_light.save_version(path, shape, bulbs, dark), "")
    except Exception as e:
        signals.saved.emit(None, plain_error(e))


# --- the photo with its bulbs --------------------------------------------------------

class LightCanvas(QWidget):
    """The photo, fitted, with a round handle on each bulb."""

    moved = Signal()                        # a bulb is being dragged
    released = Signal()
    picked = Signal(int)

    HANDLE, REACH = 11, 22                  # px: its radius, and how near a click must be

    def __init__(self):
        super().__init__()
        self.image = None
        self.bulbs, self.selected = [], -1
        self.handles = True
        self._drag = None                   # from the mouse to the middle of the dragged bulb
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(320, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAccessibleName("Photo with light bulbs. The arrow keys move the chosen bulb")

    def set_image(self, image):
        self.image = image
        self.update()

    def frame(self):
        if self.image is None:
            return QRectF()
        size = QRectF(self.image.rect()).size().scaled(QRectF(self.rect()).size(), Qt.KeepAspectRatio)
        frame = QRectF(QPointF(), size)
        frame.moveCenter(QRectF(self.rect()).center())
        return frame

    def place(self, bulb):
        """Where a bulb is on the widget."""
        frame = self.frame()
        return QPointF(frame.left() + bulb.x * frame.width(), frame.top() + bulb.y * frame.height())

    def bulb_at(self, pos):
        """The nearest bulb under the mouse, or -1."""
        if not self.handles or self.image is None:
            return -1
        near = [((self.place(bulb) - pos).manhattanLength(), i) for i, bulb in enumerate(self.bulbs)]
        distance, index = min(near, default=(self.REACH + 1, -1))
        return index if distance <= self.REACH else -1

    def move_to(self, pos):
        frame, bulb = self.frame(), self.bulbs[self.selected]
        bulb.x = min(1.0, max(0.0, (pos.x() - frame.left()) / frame.width()))
        bulb.y = min(1.0, max(0.0, (pos.y() - frame.top()) / frame.height()))
        self.update()
        self.moved.emit()

    def mousePressEvent(self, event):
        index = self.bulb_at(event.position()) if event.button() == Qt.LeftButton else -1
        if index >= 0:
            self.selected = index
            self._drag = self.place(self.bulbs[index]) - event.position()
            self.setCursor(Qt.ClosedHandCursor)
            self.picked.emit(index)
            self.update()

    def mouseMoveEvent(self, event):
        if self._drag is not None:
            self.move_to(event.position() + self._drag)
        else:
            self.setCursor(Qt.OpenHandCursor if self.bulb_at(event.position()) >= 0 else Qt.ArrowCursor)

    def mouseReleaseEvent(self, event):
        if self._drag is not None and event.button() == Qt.LeftButton:
            self._drag = None
            self.setCursor(Qt.OpenHandCursor)
            self.released.emit()

    def keyPressEvent(self, event):
        way = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, -1), Qt.Key_Down: (0, 1)}.get(event.key())
        if way is None or not self.handles or not 0 <= self.selected < len(self.bulbs):
            super().keyPressEvent(event)
            return
        step = 24 if event.modifiers() & Qt.ShiftModifier else 6
        self.move_to(self.place(self.bulbs[self.selected]) + QPointF(way[0] * step, way[1] * step))
        self.released.emit()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(T.CANVAS))
        if self.image is None:
            p.setPen(QColor(T.TEXT_2))
            p.drawText(self.rect(), Qt.AlignCenter, "Opening the photo…")
            return
        p.drawImage(self.frame(), self.image)
        if not self.handles:
            return
        for i, bulb in enumerate(self.bulbs):
            middle, chosen = self.place(bulb), i == self.selected
            radius = self.HANDLE + (2 if chosen else 0)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(0, 0, 0, 170), 5))
            p.drawEllipse(middle, radius, radius)
            p.setPen(QPen(QColor("#FFFFFF" if chosen else T.TEXT_2), 2.5))
            p.setBrush(handle_colour(bulb.kelvin))
            p.drawEllipse(middle, radius, radius)


def handle_colour(kelvin):
    light = room_light.sky_blend.to_srgb(room_light.colour(kelvin))
    return QColor(*(int(value) for value in light))


# --- the window ------------------------------------------------------------------------

class RoomLightDialog(QDialog):
    """Opened by the main window for one finished photo. `failed` says in plain words why it had to close."""

    failed = Signal(str)

    def __init__(self, parent, path, title):
        super().__init__(parent)
        self.path = Path(path)
        self.preview = self.sharp = self.shape = self.small_shape = None
        self.saving = self._close_when_saved = self._closed = False
        self._version = 0                       # goes up with every change: an older sharp picture is not shown
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self.setWindowTitle("Room Light")
        self.setModal(True)

        self.canvas = LightCanvas()
        self.canvas.moved.connect(self.changed)
        self.canvas.released.connect(lambda: self._settle_timer.start())
        self.canvas.picked.connect(lambda _index: self.show_values())
        self.build(title)
        self._draw_timer = QTimer(self, singleShot=True, interval=0)     # many mouse moves, one frame
        self._draw_timer.timeout.connect(self.draw)
        self._settle_timer = QTimer(self, singleShot=True, interval=SETTLE_MS)
        self._settle_timer.timeout.connect(self.sharpen)
        self.toast = Toast(self, T, self.canvas.geometry, self.canvas)
        self.start_over()

        self.pool = QThreadPool.globalInstance()
        self.signals = signals = Signals()
        signals.photo.connect(self.on_photo)
        signals.shape.connect(self.on_shape)
        signals.failed.connect(self.on_failed)
        signals.sharp.connect(self.on_sharp)
        signals.saved.connect(self.on_saved)
        gone = self._gone = [False]
        self.pool.start(Task(read_room, self.path, signals, lambda: not gone[0]))

        size = parent.window().size() if parent is not None else None
        self.resize(*((max(900, round(size.width() * 0.92)), max(620, round(size.height() * 0.92))) if size else (1200, 800)))

    def build(self, title):
        def button(text, slot, tip=""):
            made = AnimatedButton(text, variant="tool")
            made.setAutoDefault(False)          # Enter must not press one by surprise
            made.setToolTip(tip)
            if slot:
                made.clicked.connect(slot)
            return made
        percent = "{:.0f}%".format
        self.controls = [
            Control("light", "strength", "Strength", 0, 100, 1, percent, tip="How bright the chosen bulb is"),
            Control("light", "size", "Size", 5, 60, 1, percent, tip="How far its light reaches, in shares of the photo"),
            Control("light", "far", "Near / Far", 0, 100, 1, lambda v: f"{v:.0f}% away",
                    tip="Left: close to the camera. Right: at the back of the room"),
            Control("light", "kelvin", "Warm / Cool", 2700, 6500, 100, lambda v: f"{v:.0f} K", tip="The colour of its light",
                    ramp=tuple(handle_colour(k).name() for k in (2700, 3500, 4500, 6500)))]
        self.dark = Control("room", "dark", "Darken room", 0, 100, 1, percent, tip="Darkens the photo before the bulbs light it")
        for control in (*self.controls, self.dark):
            control.slider.valueChanged.connect(lambda _v, c=control: self.on_slider(c))

        self.add_button = button("Add light", self.add_bulb, f"Up to {MAX_BULBS} bulbs")
        self.remove_button = button("Remove", self.remove_bulb, "Takes the chosen bulb away")
        self.reset_button = button("Reset", self.reset, "One bulb and the first settings again")
        self.hold_button = button("Hold to see the original", None)
        self.hold_button.pressed.connect(self.draw)
        self.hold_button.released.connect(self.sharpen)
        self.save_button = button("Save version", self.save_version, "Writes a new file at full size. The finished photo stays as it is")
        self.close_button = button("Close", self.reject)
        self.status = help_text("")

        heading = QLabel("Room Light")
        heading.setObjectName("StepTitle")
        top = QHBoxLayout()
        top.addWidget(heading)
        top.addWidget(AiTag())
        top.addStretch(1)
        self.panel = QWidget()
        self.panel.setObjectName("Section")
        self.panel.setAttribute(Qt.WA_StyledBackground, True)
        self.panel.setFixedWidth(300)
        column = QVBoxLayout(self.panel)
        column.setContentsMargins(18, 16, 18, 18)
        column.setSpacing(12)
        column.addLayout(top)
        column.addWidget(ElidedLabel(title))
        both = QHBoxLayout()
        both.addWidget(self.add_button, 1)
        both.addWidget(self.remove_button, 1)
        column.addLayout(both)
        for control in self.controls:
            control.add_to(column)
        column.addWidget(divider())
        self.dark.add_to(column)
        column.addWidget(self.reset_button)
        column.addStretch(1)
        column.addWidget(self.status)
        column.addWidget(self.hold_button)
        column.addWidget(self.save_button)
        column.addWidget(self.close_button)

        self.note = help_text(NOTE)
        left = QVBoxLayout()
        left.setSpacing(10)
        left.addWidget(self.canvas, 1)
        left.addWidget(self.note)
        row = QHBoxLayout(self)
        row.setContentsMargins(16, 16, 16, 14)
        row.setSpacing(16)
        row.addLayout(left, 1)
        row.addWidget(self.panel)

    # --- settings ---
    @property
    def bulbs(self):
        return self.canvas.bulbs

    @property
    def bulb(self):
        return self.bulbs[self.canvas.selected] if 0 <= self.canvas.selected < len(self.bulbs) else None

    @property
    def darkness(self):
        return self.dark.value / 100

    def start_over(self):
        self.canvas.bulbs, self.canvas.selected = [Bulb(*PLACES[0], strength=FIRST)], 0
        self.dark.display(0)
        self.show_values()

    def show_values(self):
        """The sliders show the chosen bulb; what can't be used now is off."""
        ready, bulb = self.shape is not None and not self.saving, self.bulb
        shown = bulb or Bulb()
        for control, value in zip(self.controls, (shown.strength / STRONGEST * 100, shown.size * 100, 100 - shown.near * 100, shown.kelvin)):
            control.display(value)
            control.enable(ready and bulb is not None)
        self.dark.enable(ready)
        self.canvas.setEnabled(ready)
        self.canvas.handles = self.shape is not None
        self.add_button.setEnabled(ready and len(self.bulbs) < MAX_BULBS)
        self.remove_button.setEnabled(ready and bulb is not None)
        self.reset_button.setEnabled(ready)
        self.hold_button.setEnabled(self.shape is not None)
        self.save_button.setEnabled(ready and (self.darkness > 0 or any(b.strength > 0 for b in self.bulbs)))
        self.canvas.update()

    def on_slider(self, control):
        value, bulb = control.value, self.bulb
        control.label.setText(control.show(value))
        if control is not self.dark and bulb is not None:
            if control.name == "far":
                bulb.near = 1 - value / 100
            else:
                setattr(bulb, control.name, {"strength": value / 100 * STRONGEST, "size": value / 100, "kelvin": float(value)}[control.name])
        self.show_values()
        self.changed()
        self._settle_timer.start()

    def add_bulb(self):
        if len(self.bulbs) >= MAX_BULBS:
            return
        free = max(PLACES, key=lambda place: min((abs(place[0] - b.x) + abs(place[1] - b.y) for b in self.bulbs), default=0))
        self.bulbs.append(Bulb(*free) if self.bulbs else Bulb(*PLACES[0], strength=FIRST))
        self.canvas.selected = len(self.bulbs) - 1
        self.refresh()

    def remove_bulb(self):
        if self.bulb is not None:
            del self.bulbs[self.canvas.selected]
            self.canvas.selected = len(self.bulbs) - 1
            self.refresh()

    def reset(self):
        self.start_over()
        self.refresh()

    def refresh(self):
        self.show_values()
        self.changed()
        self.sharpen()

    # --- pictures ---
    def changed(self):
        self._version += 1
        self._settle_timer.stop()               # making the sharp picture now would slow the next frames down
        self._draw_timer.start()

    def draw(self):
        """One frame, small and at once."""
        if self.preview is None:
            return
        held = self.hold_button.isDown()
        self.canvas.handles = self.shape is not None and not held
        if held or self.shape is None:
            self.canvas.set_image(to_image(self.sharp))
        else:
            self.canvas.set_image(to_image(room_light.relight(self.preview, self.small_shape, self.bulbs, self.darkness)))

    def sharpen(self):
        """The same picture, sharper, a moment later."""
        self._settle_timer.stop()
        if self.shape is None:
            return
        self.draw()
        self.pool.start(Task(make_sharp, self.signals, self._version, self.sharp, self.shape, deepcopy(self.bulbs), self.darkness))

    def on_sharp(self, version, image):
        if version == self._version and not self._closed and not self.hold_button.isDown():
            self._draw_timer.stop()
            self.canvas.set_image(image)

    # --- opening ---
    def on_photo(self, preview, sharp):
        self.preview, self.sharp = preview, sharp
        self.status.setText("Finding out how deep the room is…")
        self.draw()

    def on_shape(self, shape):
        self.shape = shape
        self.small_shape = shape.resized(self.preview.shape[1], self.preview.shape[0])
        self.status.setText("Drag the bulb in the photo.")
        self.refresh()

    def on_failed(self, why):
        if not self._closed:
            self.failed.emit(why)
            self.reject()

    # --- saving ---
    def save_version(self):
        if self.saving or not self.save_button.isEnabled():
            return
        self.saving = True
        self.show_values()
        self.status.setText("Saving at full size…")
        self.pool.start(Task(save, self.signals, self.path, self.shape, deepcopy(self.bulbs), self.darkness))

    def on_saved(self, path, why):
        self.saving = False
        self.show_values()
        if path is None:
            self.status.setText("Not saved.")
            self.toast.show_message(f"The photo could not be saved. {why}", "danger", hold_ms=9000)
        else:
            self.status.setText("Saved as a new file beside the finished photo.")
            self.toast.show_message(f"Saved {path.name}", "success")
        if self._close_when_saved and path is not None:
            self.reject()
        self._close_when_saved = False

    # --- closing ---
    def reject(self):
        """Close button, Esc and the window's own X. A file that is being written is finished first."""
        if self.saving:
            self._close_when_saved = True
            self.status.setText("Closing after the photo is saved…")
            return
        self._closed = self._gone[0] = True
        self._draw_timer.stop()
        self._settle_timer.stop()
        super().reject()

    def showEvent(self, event):
        super().showEvent(event)
        dark_title_bar(self)
