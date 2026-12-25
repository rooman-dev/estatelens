"""
ui/widgets.py — small presentation widgets for the EstateLens window.

Everything here only draws. No widget reads files, runs processing or changes
what a signal means: ToggleSwitch is still a QCheckBox (isChecked, toggled,
setEnabled all behave the same), BracketList is still a QListWidget, and
BracketDelegate only decides how a row's existing text is painted.

The module and tool icons are Phosphor's (MIT), in ui/assets/icons with their licence. The other
icons are simple 24 px line drawings made for this app. All are recoloured at runtime.
"""

import os
import re
import time
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import (
    QByteArray, QEvent, QPoint, QPointF, QRectF, QSignalBlocker, QSize, QSizeF, Qt, QTimer, QUrl, QVariantAnimation, Signal,
)
from PySide6.QtGui import (
    QColor, QDesktopServices, QFont, QFontMetrics, QIcon, QLinearGradient, QPainter, QPen,
    QPixmap,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QAbstractButton, QCheckBox, QComboBox, QFrame, QLabel, QListWidget, QProgressBar, QPushButton,
    QSizePolicy, QSlider, QStyle, QStyledItemDelegate, QStyleOptionSlider, QToolTip, QWidget,
)

from core.prototype import is_own_output
from ui import motion
from ui.motion import EASE, Tween, blend
from ui.style import ICON_DIR, T, pt, sized

# --- icons --------------------------------------------------------------------

_ICON_PATHS = {
    "folder": '<path d="M3 7.5a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2V17a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "folder-out": '<path d="M3 7.5a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2V17a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>'
                  '<path d="M12 16.5v-6M9.5 13 12 10.5l2.5 2.5"/>',
    "play": '<path d="M8 5.5v13l10.5-6.5z" fill="currentColor"/>',
    "stop": '<rect x="6.5" y="6.5" width="11" height="11" rx="2" fill="currentColor"/>',
    "sky": '<path d="M7 18.5h10a4 4 0 0 0 .6-7.95A5.5 5.5 0 0 0 6.9 11.2 3.65 3.65 0 0 0 7 18.5z"/>',
    "image": '<rect x="3" y="4.5" width="18" height="15" rx="2"/><circle cx="8.5" cy="9.5" r="1.6"/>'
             '<path d="m21 15.5-4.5-4.5L7 19.5"/>',
    "swap": '<path d="M4 8h13.5M14 4.5 17.5 8 14 11.5M20 16H6.5M10 12.5 6.5 16l3.5 3.5"/>',
    "save": '<path d="M12 4v10.5M7.5 10 12 14.5 16.5 10M5 19h14"/>',
    "alert": '<path d="M10.3 4.8 2.9 17.6A2 2 0 0 0 4.6 20.6h14.8a2 2 0 0 0 1.7-3L13.7 4.8a2 2 0 0 0-3.4 0z"/>'
             '<path d="M12 10v3.5M12 17h.01"/>',
    "layers": '<path d="m12 3.5 8.5 4.5-8.5 4.5L3.5 8z"/><path d="m3.5 12 8.5 4.5 8.5-4.5"/>'
              '<path d="m3.5 16 8.5 4.5 8.5-4.5"/>',
    "external": '<path d="M14 4h6v6M20 4l-8.5 8.5"/>'
                '<path d="M18 14v4a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4"/>',
    "arrow": '<path d="M5 12h14M13 6l6 6-6 6"/>',
    "close": '<path d="M6 6l12 12M18 6 6 18"/>',
    "compare": '<rect x="3" y="4.5" width="18" height="15" rx="2"/><path d="M12 2.5v19"/>'
               '<path d="m7.5 10.5-2 1.5 2 1.5M16.5 10.5l2 1.5-2 1.5"/>',
    "drop": '<path d="M12 4v10.5M7.5 10 12 14.5 16.5 10"/><path d="M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/>',
}


@lru_cache(maxsize=None)
def _asset(name):
    return (ICON_DIR / f"{name}.svg").read_text(encoding="utf-8")


def _svg(name, colour):
    if name not in _ICON_PATHS:                 # "module_sky", "tool_fit": a file in ui/assets/icons
        return _asset(name).replace("currentColor", colour)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
            f'stroke="{colour}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" '
            f'color="{colour}">{_ICON_PATHS[name].replace("currentColor", colour)}</svg>')


@lru_cache(maxsize=256)
def icon_pixmap(name, colour, pixels):
    """One icon, `pixels` real screen pixels square. In a widget use draw_icon, which finds the number."""
    pixmap = QPixmap(pixels, pixels)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    QSvgRenderer(QByteArray(_svg(name, colour).encode())).render(painter)
    painter.end()
    return pixmap


def draw_icon(p, x, y, name, colour=T.TEXT, size=16):
    """Draw an icon `size` px square at (x, y), made for the screen `p` paints on: one pixel of the
    icon is one pixel of the screen, at every Windows scale, so it is never resized or blurred."""
    to_screen = p.deviceTransform()
    scale = to_screen.m11()
    pixels = max(1, round(size * scale))
    corner = to_screen.map(QPointF(x, y))
    p.save()
    p.resetTransform()                      # what stays is the screen's own scale
    ratio = p.deviceTransform().m11()
    pixmap = QPixmap(icon_pixmap(name, colour, pixels))
    pixmap.setDevicePixelRatio(ratio)
    p.drawPixmap(p.deviceTransform().inverted()[0].map(QPointF(round(corner.x()), round(corner.y()))), pixmap)
    p.restore()


class IconView(QWidget):
    """One icon as a widget."""

    def __init__(self, size):
        super().__init__()
        self.setFixedSize(size, size)
        self._icon = None

    def show_icon(self, name, colour=T.TEXT):
        self._icon = name, colour
        self.update()

    def paintEvent(self, _event):
        if self._icon:
            draw_icon(QPainter(self), 0, 0, *self._icon, self.width())


def app_logo(pixels):
    """The EstateLens mark, `pixels` square: a black house on a white square."""
    pixmap = QPixmap(pixels, pixels)
    pixmap.fill(Qt.transparent)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(T.ACCENT))
    p.drawRoundedRect(QRectF(0, 0, pixels, pixels), pixels * 0.2, pixels * 0.2)
    house = round(pixels * 0.64 / 2) * 2 + pixels % 2       # the same space on both sides
    draw_icon(p, (pixels - house) / 2, (pixels - house) / 2, "module_scene", T.ACCENT_INK, house)
    p.end()
    return pixmap


def window_icon():
    """The logo in every size Windows asks for from 100% to 200%, so that it never has to resize one."""
    result = QIcon()
    for pixels in (16, 20, 24, 28, 32, 40, 48, 64, 72, 96, 128, 256):
        result.addPixmap(app_logo(pixels))
    return result


def paint_shadow(p, rect, radius, blur=14, drop=6, strength=0.5):
    """A soft shadow under a rounded rectangle, painted before the rectangle itself."""
    p.save()
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    layers = max(3, round(blur / 2))
    shade = QColor(0, 0, 0)
    shade.setAlphaF(1 - (1 - strength) ** (1 / layers))      # together the layers reach `strength`
    p.setBrush(shade)
    for n in range(layers):
        grow = blur * (1 - n / layers) - blur * 0.35
        p.drawRoundedRect(rect.adjusted(-grow, -grow + drop, grow, grow + drop), radius + max(0, grow), radius + max(0, grow))
    p.restore()


def ai_gradient(rect):
    gradient = QLinearGradient(rect.topLeft(), rect.bottomRight())
    for place, colour in zip((0, 0.55, 1), T.AI):
        gradient.setColorAt(place, QColor(colour))
    return gradient


def draw_ai_tag(p, rect, base, opacity=1.0, px=10.5):
    """The "AI" tag: the only thing in the window with a gradient."""
    p.save()
    p.setOpacity(opacity)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(ai_gradient(rect))
    p.drawRoundedRect(rect, 4, 4)
    p.setFont(sized(base, px, QFont.Bold))
    p.setPen(QColor(T.ACCENT_INK))
    p.drawText(rect, Qt.AlignCenter, "AI")
    p.restore()


class AiTag(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(24, 20)
        self.setAccessibleName("AI")

    def paintEvent(self, _event):
        draw_ai_tag(QPainter(self), QRectF(self.rect()), self.font(), px=12.5)


# --- labels -------------------------------------------------------------------

class ElidedLabel(QLabel):
    """A one-line label that shortens long text with '…' instead of widening the window.

    The full text stays available as the tooltip, so nothing is lost.
    """

    def __init__(self, text="", parent=None, elide=Qt.ElideMiddle):
        super().__init__(text, parent)
        self._elide = elide                      # middle keeps both ends of a path visible
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setToolTip(text)

    def setText(self, text):
        super().setText(text)
        self.setToolTip(text)

    def minimumSizeHint(self):
        return QSize(40, super().minimumSizeHint().height())

    def paintEvent(self, _event):
        painter = QPainter(self)
        rect = self.contentsRect().adjusted(2, 0, -2, 0)
        painter.setPen(self.palette().color(self.foregroundRole()))
        text = self.fontMetrics().elidedText(self.text(), self._elide, rect.width())
        painter.drawText(rect, int(self.alignment()) | Qt.AlignVCenter, text)


def section_title(text):
    """Small heading for a panel section."""
    label = QLabel(text)
    label.setObjectName("SectionTitle")
    return label


def field_label(text):
    label = QLabel(text)
    label.setObjectName("FieldLabel")
    return label


def help_text(text):
    """A short muted line under a control, so its effect is visible without hovering."""
    label = QLabel(text)
    label.setObjectName("HelpText")
    label.setWordWrap(True)
    return label


def divider():
    line = QFrame()
    line.setObjectName("Divider")
    line.setFrameShape(QFrame.NoFrame)
    return line


class ProgressBar(QProgressBar):
    """QProgressBar that announces range and value changes, so a label beside it can show
    "2 / 5 photos" while the bar itself stays a thin line. Behaves exactly like QProgressBar."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ranged = False                       # no real range until the first scan sets one
        self.thickness = 8                        # px
        self.partial = 0.0                        # how far the photos in progress are, in photos
        self._shown = Tween(self)                 # the fill glides to the new value

    def _fraction(self):
        span = self.maximum() - self.minimum()
        if span <= 0 or self.value() < self.minimum():     # value() is -1 before anything is set
            return 0.0
        return min(1.0, (self.value() - self.minimum() + self.partial) / span)

    def set_partial(self, photos):
        self.partial = photos
        self._follow()

    def _follow(self):
        target = self._fraction()
        # Going back to zero (a new scan) is a reset, not progress: jump.
        if target < self._shown.value:
            self._shown.set(target)
        else:
            self._shown.to(target, 420)

    def setMaximum(self, maximum):
        super().setMaximum(maximum)
        self.ranged = True
        self._follow()
        self.changed.emit()

    def setValue(self, value):
        super().setValue(value)
        self._follow()
        self.changed.emit()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        h = min(float(self.thickness), self.height())
        track = QRectF(0, (self.height() - h) / 2, self.width(), h)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, 31))
        p.drawRoundedRect(track, 3, 3)
        share = max(0.0, min(1.0, self._shown.value))
        if share > 0:
            p.setBrush(QColor(T.SUCCESS))
            p.drawRoundedRect(QRectF(track.left(), track.top(), max(h, track.width() * share), h), 3, 3)

    def label_text(self):
        return self.text() if self.ranged and self.maximum() > 0 else ""


# --- toggle switch --------------------------------------------------------------

class ToggleSwitch(QCheckBox):
    """A QCheckBox painted as an on/off switch, label on the left, switch on the right.

    It is still a QCheckBox: isChecked(), setChecked(), toggled and setEnabled()
    are untouched, so code that used the checkbox works unchanged.
    """

    TRACK_W, TRACK_H = 36, 21

    def __init__(self, text, parent=None):
        super().__init__(text, parent)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)          # ring only for keyboard users, not after a click
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._pos = 0.0
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(motion.duration(160))
        self._anim.setEasingCurve(EASE)
        self._anim.valueChanged.connect(self._set_pos)
        self.toggled.connect(self._animate)
        self._press = Tween(self)                  # the knob stretches a little while held
        self.pressed.connect(lambda: self._press.to(1.0, motion.PRESS))
        self.released.connect(lambda: self._press.to(0.0, motion.HOVER_IN))
        self._hover = Tween(self)
        self.setAttribute(Qt.WA_Hover, True)

    def event(self, event):
        if event.type() == QEvent.HoverEnter:
            self._hover.to(1.0, motion.HOVER_IN)
        elif event.type() == QEvent.HoverLeave:
            self._hover.to(0.0, motion.HOVER_OUT)
        return super().event(event)

    def _set_pos(self, value):
        self._pos = float(value)
        self.update()

    def _animate(self, on):
        self._anim.stop()
        if not self.isVisible():                  # nothing to watch: jump straight there
            self._set_pos(1.0 if on else 0.0)
            return
        self._anim.setStartValue(self._pos)
        self._anim.setEndValue(1.0 if on else 0.0)
        self._anim.start()

    def showEvent(self, event):
        super().showEvent(event)
        self._set_pos(1.0 if self.isChecked() else 0.0)

    def sizeHint(self):
        fm = self.fontMetrics()
        return QSize(fm.horizontalAdvance(self.text()) + self.TRACK_W + 16, max(self.TRACK_H, fm.height()) + 8)

    def minimumSizeHint(self):
        return QSize(self.TRACK_W + 60, self.sizeHint().height())

    def hitButton(self, pos):
        return self.rect().contains(pos)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        enabled = self.isEnabled()
        if not enabled:
            p.setOpacity(0.45)

        # Label, left.
        p.setPen(QColor(T.TEXT))
        text_rect = QRectF(0, 0, self.width() - self.TRACK_W - 12, self.height())
        p.drawText(text_rect, Qt.AlignLeft | Qt.AlignVCenter,
                   self.fontMetrics().elidedText(self.text(), Qt.ElideRight, int(text_rect.width())))

        # Track, right.
        x = self.width() - self.TRACK_W - 1
        y = (self.height() - self.TRACK_H) / 2
        track = QRectF(x, y, self.TRACK_W, self.TRACK_H)
        hover = self._hover.value if enabled else 0.0
        p.setPen(Qt.NoPen)
        p.setBrush(blend(blend(T.TRACK, "#5A6172", hover), T.ACCENT, self._pos))
        p.drawRoundedRect(track, 6, 6)

        if self.hasFocus():
            p.setPen(QPen(QColor(T.ACCENT_TEXT), 1.5))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(track.adjusted(-2.5, -2.5, 2.5, 2.5), 8, 8)

        # Knob: slides with the state, and stretches towards the middle while the mouse is held.
        d = self.TRACK_H - 6
        stretch = 4 * self._press.value
        kx = x + 3 + (self.TRACK_W - d - 6) * self._pos - stretch * self._pos
        p.setPen(Qt.NoPen)
        p.setBrush(blend(T.ACCENT, T.ACCENT_INK, self._pos))      # dark knob on white
        p.drawRoundedRect(QRectF(kx, y + 3, d + stretch, d), 4, 4)


class AutoSwitch(ToggleSwitch):
    """Auto or Manual, side by side. Still a check box: checked means Auto."""

    def __init__(self, parent=None):
        super().__init__("Auto", parent)

    def sizeHint(self):
        return QSize(160, 36)

    def minimumSizeHint(self):
        return self.sizeHint()

    def hitButton(self, pos):
        """Only the half that is not chosen does something."""
        return self.rect().contains(pos) and (pos.x() < self.width() / 2) != self.isChecked()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if not self.isEnabled():
            p.setOpacity(0.45)
        area = QRectF(self.rect())
        p.setPen(QPen(QColor(T.ACCENT), 1) if self.hasFocus() else Qt.NoPen)
        p.setBrush(QColor(T.WELL))
        p.drawRoundedRect(area.adjusted(0.5, 0.5, -0.5, -0.5), 5, 5)
        half = (area.width() - 6) / 2
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(T.ACCENT))
        p.drawRoundedRect(QRectF(3 + half * (1 - self._pos), 3, half, area.height() - 6), 5, 5)
        for n, text in enumerate(("Auto", "Manual")):
            chosen = self._pos if n == 0 else 1 - self._pos
            p.setFont(sized(self.font(), T.FONT_PX, QFont.DemiBold if chosen > 0.5 else QFont.Medium))
            p.setPen(blend(blend(T.TEXT_2, T.TEXT, self._hover.value), T.ACCENT_INK, chosen))
            p.drawText(QRectF(3 + half * n, 3, half, area.height() - 6), Qt.AlignCenter, text)


class Slider(QSlider):
    """A QSlider with a small upright handle. White from its resting point to the handle: from 0 for a
    range that goes both ways, else from the left. `ramp`: colours that show what each end means."""

    def __init__(self, ramp=()):
        super().__init__(Qt.Horizontal)
        self.ramp = ramp
        self._hover = Tween(self)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)

    def enterEvent(self, event):
        self._hover.to(1.0, motion.HOVER_IN)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hover.to(0.0, motion.HOVER_OUT)
        super().leaveEvent(event)

    def paintEvent(self, _event):
        option = QStyleOptionSlider()
        self.initStyleOption(option)
        handle = QRectF(self.style().subControlRect(QStyle.CC_Slider, option, QStyle.SC_SliderHandle, self))
        middle, reach = self.height() / 2, self.width() - handle.width()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if not self.isEnabled():
            p.setOpacity(0.4)
        track = QRectF(0, middle - 3, self.width(), 6)
        p.setPen(Qt.NoPen)
        if self.ramp:
            colours = QLinearGradient(track.topLeft(), track.topRight())
            for n, colour in enumerate(self.ramp):
                colours.setColorAt(n / (len(self.ramp) - 1), QColor(colour))
            p.setBrush(colours)
        else:
            p.setBrush(QColor(T.TRACK))
        p.drawRoundedRect(track, 3, 3)
        x = handle.center().x()
        if not self.ramp:
            rest = (max(0, self.minimum()) - self.minimum()) / (self.maximum() - self.minimum()) if self.minimum() < 0 else 0
            start = rest * reach + handle.width() / 2 if rest else 0
            p.setBrush(QColor(T.ACCENT))
            p.drawRoundedRect(QRectF(min(start, x), track.top(), abs(x - start), 6), 3, 3)
        knob = QRectF(x - 5, middle - 10, 10, 20)
        ring = QColor(255, 255, 255, 128)
        ring.setAlphaF(0.5 * (1.0 if self.hasFocus() else self._hover.value))
        p.setBrush(ring)
        p.drawRoundedRect(knob.adjusted(-6, -5, 6, 5), 8, 8)
        p.setBrush(QColor(T.SECTION))                       # a gap, so the handle stands clear of the track
        p.drawRoundedRect(knob.adjusted(-4, -3, 4, 3), 6, 6)
        p.setBrush(QColor(T.ACCENT))
        p.drawRoundedRect(knob, 4, 4)


class PickBox(QComboBox):
    """A list to pick from, closed. The mouse wheel scrolls the panel instead of changing it."""

    def __init__(self):
        super().__init__()
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)
        self.setMinimumWidth(80)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def wheelEvent(self, event):
        event.ignore()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        area = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(QColor(T.ACCENT), 1) if self.hasFocus() else Qt.NoPen)
        p.setBrush(QColor(T.HOVER if self.isEnabled() and self.underMouse() else T.RAISED))
        p.drawRoundedRect(area, T.RADIUS, T.RADIUS)
        p.setPen(QColor(T.TEXT if self.isEnabled() else T.TEXT_OFF))
        room = area.adjusted(13, 0, -34, 0)
        text = self.currentText() if self.currentIndex() >= 0 else self.placeholderText()
        p.drawText(room, Qt.AlignLeft | Qt.AlignVCenter, self.fontMetrics().elidedText(text, Qt.ElideRight, int(room.width())))
        p.setPen(QPen(p.pen().color(), 1.7, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        x, y = area.right() - 17, area.center().y()
        p.drawPolyline([QPointF(x - 4.5, y - 2), QPointF(x, y + 2.5), QPointF(x + 4.5, y - 2)])


# --- buttons and tabs that move ---------------------------------------------------

class AnimatedButton(QPushButton):
    """A flat QPushButton painted by hand, so hover and press can fade.

    Still a QPushButton: clicked, setText, setIcon, setEnabled, setShortcut and the
    behave as before. Variants:
      "primary"  white with black text (Process)
      "tool"     grey
      "ghost"    text only
    """

    PAD = {"primary": 20, "tool": 10, "ghost": 8}
    HEIGHT = {"primary": 46, "tool": 36, "ghost": 28}
    MARGIN = {"primary": 1, "tool": 1, "ghost": 1}

    def __init__(self, text="", parent=None, variant="tool", trailing=None):
        super().__init__(text, parent)
        self.variant = variant
        self._leading, self._trailing = None, trailing
        self._hover = Tween(self)
        self._press = Tween(self)
        self.setAttribute(Qt.WA_Hover, True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)          # focus ring for keyboard users only
        self.pressed.connect(lambda: self._press.to(1.0, motion.PRESS))
        self.released.connect(lambda: self._press.to(0.0, motion.HOVER_IN))

    def set_leading(self, name):
        """An icon before the text, or None."""
        self._leading = name
        self.updateGeometry()
        self.update()

    def set_trailing(self, name):
        """An icon after the text (an arrow on the main button), or None."""
        self._trailing = name
        self.updateGeometry()
        self.update()

    def _font(self):
        return sized(self.font(), T.FONT_PX, QFont.DemiBold if self.variant == "primary" else QFont.Medium)

    def _extras(self):
        return (24 if self._leading else 0) + (24 if self._trailing else 0)

    def sizeHint(self):
        fm = QFontMetrics(self._font())
        width = fm.horizontalAdvance(self.text()) + 2 * self.PAD[self.variant] + self._extras() + 4
        return QSize(width, self.HEIGHT[self.variant] + 2 * self.MARGIN[self.variant])

    def minimumSizeHint(self):
        # Beside another button in a narrow panel it may give way; the label is then shortened.
        hint = self.sizeHint()
        return hint if self.variant == "primary" else QSize(min(hint.width(), 100), hint.height())

    def event(self, event):
        kind = event.type()
        if kind == QEvent.HoverEnter:
            self._hover.to(1.0, motion.HOVER_IN)
        elif kind == QEvent.HoverLeave:
            self._hover.to(0.0, motion.HOVER_OUT)
        return super().event(event)

    def changeEvent(self, event):
        if event.type() == QEvent.EnabledChange and not self.isEnabled():
            self._hover.set(0.0)
            self._press.set(0.0)
        super().changeEvent(event)

    def _colours(self, h, pr):
        """(fill, text) for the current hover and press."""
        if self.variant == "primary" and self.isEnabled():
            return blend(blend(T.ACCENT, T.ACCENT_HOVER, h), T.ACCENT_PRESSED, pr), QColor(T.ACCENT_INK)
        rest = QColor(T.RAISED)
        if self.variant == "ghost":
            rest.setAlpha(0)
        return (blend(blend(rest, T.HOVER, h), T.PRESSED, pr) if self.isEnabled() else rest,
                QColor(T.TEXT if self.isEnabled() else T.TEXT_OFF))

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        enabled = self.isEnabled()
        h = self._hover.value if enabled else 0.0
        pr = self._press.value if enabled else 0.0
        m = self.MARGIN[self.variant]
        body = QRectF(self.rect()).adjusted(1, m, -1, -m)
        fill, text = self._colours(h, pr)
        if enabled and self.variant != "ghost":
            paint_shadow(p, body.adjusted(1, 1, -1, -2), T.RADIUS, blur=2, drop=1, strength=0.35)
        p.setPen(Qt.NoPen)
        p.setBrush(fill)
        p.drawRoundedRect(body.adjusted(0.5, 0.5, -0.5, -0.5), T.RADIUS, T.RADIUS)
        if self.isChecked():
            p.setPen(QPen(QColor(T.ACCENT), 1))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(body.adjusted(0.5, 0.5, -0.5, -0.5), T.RADIUS, T.RADIUS)
        if self.hasFocus():
            p.setPen(QPen(text, 1))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(body.adjusted(3.5, 3.5, -3.5, -3.5), T.RADIUS, T.RADIUS)

        # Leading icon, text, trailing arrow: centred together.
        font = self._font()
        p.setFont(font)
        fm = QFontMetrics(font)
        room = body.width() - 2 * self.PAD[self.variant] - self._extras()
        label = fm.elidedText(self.text(), Qt.ElideRight, int(max(10, room)))
        content = fm.horizontalAdvance(label) + self._extras()
        x = body.center().x() - content / 2
        if self._leading:
            draw_icon(p, x, body.center().y() - 8, self._leading, text.name())
            x += 24
        p.setPen(text)
        text_w = fm.horizontalAdvance(label)
        p.drawText(QRectF(x, body.top(), text_w + 2, body.height()), Qt.AlignLeft | Qt.AlignVCenter, label)
        if self._trailing:
            draw_icon(p, x + text_w + 8 + 3 * h, body.center().y() - 8, self._trailing, text.name())


# --- bracket list -------------------------------------------------------------

class BracketList(QListWidget):
    """The shoot as a list of photos, with a friendly empty state instead of a blank panel.

    The window still adds one row per bracket, one per file and one per warning. File rows are
    hidden (their names are in the Exposures step and the tooltip); a warning takes a whole line.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setResizeMode(QListWidget.Adjust)
        self.low = False                          # a low window: smaller pictures, so more photos fit
        self.setItemDelegate(BracketDelegate(self))
        # Hover fades in and out per row instead of snapping; the delegate reads hover_level().
        self._hover_row = -1
        self._levels = {}
        self._clock = time.perf_counter()
        self._tick = QTimer(self)
        self._tick.setInterval(16)
        self._tick.timeout.connect(self._advance)
        self._button_row = -1                     # row whose Compare button the mouse is over
        self._button = Tween(self.viewport())     # that button's hover, 0..1

    def focusInEvent(self, event):
        """Qt would pick the first photo by itself here. No photo selected means the whole shoot."""
        if self.currentItem() is not None:
            super().focusInEvent(event)
            return
        with QSignalBlocker(self):
            super().focusInEvent(event)
            self.setCurrentItem(None)

    def room(self):
        """Width for the cells, the same with and without a scroll bar."""
        return self.width()

    def set_low(self, low):
        if low != self.low:
            self.low = low
            self.scheduleDelayedItemsLayout()

    def content_height(self):
        """What all visible rows need together."""
        return sum(self.sizeHintForRow(row) for row in range(self.count()) if not self.item(row).isHidden())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.scheduleDelayedItemsLayout()         # the cells share the new width

    def compare_hover(self, row):
        return self._button.value if row == self._button_row else 0.0

    def _track_button(self, pos):
        index = self.indexAt(pos)
        delegate = self.itemDelegate()
        over = (index.isValid() and hasattr(delegate, "compare_rect_for")
                and delegate.compare_rect_for(self.visualRect(index), index).contains(QPointF(pos)))
        row = index.row() if over else -1
        if row != self._button_row:
            self._button_row = row
            self._button.set(0.0)
            if row >= 0:
                self._button.to(1.0, motion.HOVER_IN)
            self.viewport().setCursor(Qt.PointingHandCursor if row >= 0 else Qt.ArrowCursor)
            self.viewport().update()

    def hover_level(self, row):
        return EASE.valueForProgress(self._levels.get(row, 0.0))

    def _set_hover(self, row):
        if row == self._hover_row:
            return
        self._hover_row = row
        if not motion.motion_enabled():
            self._levels = {row: 1.0} if row >= 0 else {}
            self.viewport().update()
            return
        if not self._tick.isActive():
            self._clock = time.perf_counter()
            self._tick.start()

    def _advance(self):
        now = time.perf_counter()
        dt, self._clock = (now - self._clock) * 1000, now
        moving = False
        for row in set(self._levels) | ({self._hover_row} if self._hover_row >= 0 else set()):
            level = self._levels.get(row, 0.0)
            if row == self._hover_row:
                level = min(1.0, level + dt / motion.HOVER_IN)
            else:
                level = max(0.0, level - dt / motion.HOVER_OUT)
            if level <= 0.0:
                self._levels.pop(row, None)
            else:
                self._levels[row] = level
            moving = moving or 0.0 < level < 1.0
        if not moving:
            self._tick.stop()
        self.viewport().update()

    def mouseMoveEvent(self, event):
        pos = event.position().toPoint()
        self._set_hover(self.indexAt(pos).row())
        self._track_button(pos)
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        self._set_hover(-1)
        self._track_button(QPoint(-1, -1))
        super().leaveEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.count():
            return
        p = QPainter(self.viewport())
        p.setRenderHint(QPainter.Antialiasing)
        area = self.viewport().rect()
        cx, cy = area.center().x(), area.center().y() - 40
        draw_icon(p, cx - 18, cy - 18, "layers", T.TEXT_3, 36)
        title = QFont(self.font())
        title.setPointSizeF(pt(14.5))
        title.setWeight(QFont.DemiBold)
        p.setFont(title)
        p.setPen(QColor(T.TEXT))
        p.drawText(QRectF(16, cy + 28, area.width() - 32, 20), Qt.AlignHCenter, "No photos to show")
        body = QFont(self.font())
        body.setPointSizeF(pt(13.5))
        p.setFont(body)
        p.setPen(QColor(T.TEXT_3))
        p.drawText(QRectF(24, cy + 52, area.width() - 48, 60), Qt.AlignHCenter | Qt.TextWordWrap,
                   "Choose a folder of RAW, TIFF or JPEG photos.")


UPDATING = "Updating…"                          # row note while a slider change is applied
# How a photo was made, not something to check in it.
ONLY_INFO = ("full size (tiled", "JPEG only", "sky kept: interior")
KEPT = ("sky kept: mask unsure", "sky kept: scene unsure", "adjustment not applied", "This sky may not match")
PROBLEM = ("failed", "couldn't", "didn't finish")


class BracketDelegate(QStyledItemDelegate):
    """Paints one photo as a row: its picture, its name, and its state in a few words.

    MainWindow still writes plain text into each row ("Photo 2  (-2 EV, 0 EV)  — ✓ out.jpg · web ✓").
    This delegate reads that text: `_parse` splits it and `_state` picks the words. Hovering a row
    shows the full text, and the right panel shows its warnings.
    """

    PICTURE = QSizeF(62, 46)
    COMPARE = 26                        # side of the Compare button on a finished photo's picture
    compareClicked = Signal(int)        # bracket index: its Compare button was clicked

    def _low(self):
        return getattr(self.parent(), "low", False)

    @staticmethod
    def _cell(rect):
        return QRectF(rect).adjusted(0, 0.5, 0, -0.5)

    def _picture_rect(self, cell):
        height = 38 if self._low() else self.PICTURE.height()
        return QRectF(cell.left() + 7, cell.center().y() - height / 2, self.PICTURE.width(), height)

    def _compare_rect(self, cell, row):
        """Where a finished photo's Compare button sits: in the middle of its picture."""
        if row.get("kind") != "header" or row.get("state") not in ("done", "problem"):
            return QRectF()
        button = QRectF(0, 0, self.COMPARE, self.COMPARE)
        button.moveCenter(self._picture_rect(cell).center())
        return button

    def compare_rect_for(self, option_rect, index):
        return self._compare_rect(self._cell(option_rect), self._parse(index))

    def editorEvent(self, event, model, option, index):
        kind = event.type()
        if kind in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease, QEvent.MouseButtonDblClick):
            if (event.button() == Qt.LeftButton
                    and self.compare_rect_for(option.rect, index).contains(event.position())):
                if kind == QEvent.MouseButtonRelease and index.data(Qt.UserRole) is not None:
                    self.compareClicked.emit(int(index.data(Qt.UserRole)))
                return True
        return super().editorEvent(event, model, option, index)

    def _parse(self, index):
        text = index.data(Qt.DisplayRole) or ""
        bracket = index.data(Qt.UserRole)
        if text.startswith("⚠"):
            return {"kind": "warning", "text": text.lstrip("⚠ ").strip()}
        if bracket is None:
            return {"kind": "error", "text": text}
        if text.startswith(" "):
            return {"kind": "file", "text": text.strip()}
        base, _sep, status = text.partition("  —")
        title, _sep, rest = base.partition("  (")
        detail_line = f"({rest}".strip() if rest else ""
        if "⚠" in detail_line:
            exposures, _, warning = detail_line.partition("⚠")
            detail_line = f"⚠{warning} · {exposures.strip()}"
        quality, reasons = index.data(QUALITY_ROLE) or (None, [])
        if quality == "warn" and reasons:
            detail_line = f"⚠ {reasons[0]} · {detail_line}"
        status = status.strip()
        state, detail = "ready", ""
        if status.startswith("working"):
            state = "working"
        elif status.startswith("✓"):
            state, detail = "done", status[1:].strip()
        elif status.startswith("⚠"):
            state, detail = "problem", status[1:].strip()
        elif status.startswith("not processed"):
            detail = status[0].upper() + status[1:]
        elif status.startswith("✗"):
            state, detail = "failed", status[1:].strip()
        elif status.startswith("skipped"):
            state, detail = "skipped", status.partition(": ")[2]
        if state == "problem":
            parts = detail.split(" · ")
            issues = [part for part in parts if any(word in part for word in PROBLEM)]
            detail = "⚠ " + " · ".join(issues + [part for part in parts if part not in issues]).lstrip("⚠ ")
        # An outdoor photo that kept its old sky: the reason gets its own line, because after the
        # long file name, or beside the Compare button, it would be cut off.
        parts = detail.split(" · ")
        kept = [part for part in parts if part.startswith((*KEPT, UPDATING))]
        if kept:
            detail = " · ".join(part for part in parts if part not in kept)
        steps, current = index.data(STEPS_ROLE) or ((), "")
        return {"kind": "header", "title": title.strip(), "sub": detail_line, "state": state, "detail": detail,
                "note": " · ".join(kept),
                "steps": steps, "current": current if state == "working" else "",
                "quality": quality}

    def sizeHint(self, option, index):
        room = self.parent().room() if isinstance(self.parent(), BracketList) else option.rect.width() or 200
        row = self._parse(index)
        if row["kind"] != "header":
            wide = int(self._notice_rect(QRectF(0, 0, room, 0)).width())
            text = QFontMetrics(sized(option.font, T.SMALL_PX)).boundingRect(0, 0, wide, 2000, Qt.TextWordWrap, row["text"])
            return QSize(room, text.height() + 12)
        return QSize(room, 46 if self._low() else 57)

    def helpEvent(self, event, view, option, index):
        if event is not None and index.isValid():
            _verdict, reasons = index.data(QUALITY_ROLE) or (None, [])
            QToolTip.showText(event.globalPos(), "\n• ".join([index.data(Qt.DisplayRole), *reasons]), view)
            return True
        return super().helpEvent(event, view, option, index)

    def paint(self, p, option, index):
        row = self._parse(index)
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        cell = self._cell(option.rect)
        if row["kind"] != "header":
            self._paint_notice(p, cell, row, option.font)
            p.restore()
            return
        selected = bool(option.state & QStyle.State_Selected)
        level_of = getattr(option.widget, "hover_level", None)
        hover = level_of(index.row()) if level_of else (1.0 if option.state & QStyle.State_MouseOver else 0.0)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(T.ACCENT_SOFT) if selected else blend(T.PANEL, T.ROW_HOVER, hover))
        p.drawRoundedRect(cell, T.RADIUS, T.RADIUS)

        picture = self._picture_rect(cell)
        pixmap = index.data(THUMB_ROLE)
        if pixmap is not None:
            size = QSizeF(pixmap.size())
            part = QSizeF(picture.size()).scaled(size, Qt.KeepAspectRatio)      # fill the cell, cut the rest
            source = QRectF((size.width() - part.width()) / 2, (size.height() - part.height()) / 2,
                            part.width(), part.height())
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.setOpacity(0.35 if row["state"] == "skipped" else 1.0)
            p.drawPixmap(picture, pixmap, source)
            p.setOpacity(1.0)
        else:
            p.fillRect(picture, QColor(T.SECTION))

        text, colour = self._state(row)
        line = QRectF(picture.right() + 11, 0, cell.right() - picture.right() - 16, 19)
        p.setFont(sized(option.font, T.FONT_PX, QFont.Medium))
        p.setPen(QColor(T.TEXT))
        line.moveCenter(QPointF(line.center().x(), cell.center().y() - 10))
        p.drawText(line, Qt.AlignLeft | Qt.AlignVCenter, p.fontMetrics().elidedText(row["title"], Qt.ElideRight, int(line.width())))
        p.setFont(sized(option.font, T.SMALL_PX))
        p.setPen(QColor(colour))
        line.translate(0, 19)
        p.drawText(line, Qt.AlignLeft | Qt.AlignVCenter, p.fontMetrics().elidedText(text, Qt.ElideRight, int(line.width())))
        if row["state"] == "working" and row["steps"]:           # modules that have ended, out of all
            share = modules_done(row["steps"]) / len(MODULES)
            track = QRectF(line.left(), cell.bottom() - 6, line.width(), 4)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 255, 255, 31))
            p.drawRoundedRect(track, 2, 2)
            p.setBrush(QColor(T.SUCCESS))
            p.drawRoundedRect(QRectF(track.left(), track.top(), track.width() * share, 4), 2, 2)

        button = self._compare_rect(cell, row)
        if not button.isNull() and hover > 0:
            hover_of = getattr(option.widget, "compare_hover", None)
            h = hover_of(index.row()) if hover_of else 0.0
            ground = blend(T.CANVAS, T.ACCENT, h)
            ground.setAlphaF(0.85)
            p.setOpacity(hover)
            p.setPen(Qt.NoPen)
            p.setBrush(ground)
            p.drawRoundedRect(button, 5, 5)
            draw_icon(p, button.center().x() - 9, button.center().y() - 9, "compare", T.ACCENT_INK if h > 0.5 else T.ACCENT, 18)
        p.restore()

    _STATES = {
        "ready": ("Ready", T.TEXT_2), "working": ("Working", T.TEXT), "done": ("Finished", T.SUCCESS),
        "problem": ("Problem", T.WARNING), "failed": ("Failed", T.DANGER), "skipped": ("Skipped", T.DANGER),
    }

    @classmethod
    def _state(cls, row):
        """The one line under the name, with its colour. The full text is in the right panel."""
        state = row["state"]
        if row["note"] == UPDATING:
            return UPDATING, T.TEXT
        if state == "working":
            running = next((step for step, status in zip(PIPELINE_STEPS, row["steps"]) if status == "running"), None)
            words = WORK_WORDS[running[0]] if running else "Working"
            return f"{words}, {min(modules_done(row['steps']) + 1, len(MODULES))} of {len(MODULES)}", T.TEXT_2
        if state in ("ready", "done") and cls.needs_a_look(row):
            return "Needs a look", T.WARNING
        if state == "ready" and row["steps"]:
            return "Waiting", T.TEXT_2                  # queued in this run
        return cls._STATES[state]

    @classmethod
    def needs_a_look(cls, row):
        """True if a warning says something about this photo's result, not only how it was made."""
        if row["note"] and row["note"] != UPDATING:
            return True
        texts = re.findall(r"⚠\s*([^·⚠]+)", f"{row['detail']} · {row['sub']}")         # all of them, not only the first
        return any(not text.startswith(ONLY_INFO) for text in texts)

    def wants_a_look(self, index):
        """True if the finished photo's row in the list asks the user to look at it."""
        row = self._parse(index)
        return row["state"] == "problem" or row["state"] == "done" and self.needs_a_look(row)

    @staticmethod
    def _lines(row):
        """The lines under the name, with their colours: one, or two when a photo has both a
        quality warning and a sky or slider note, so that neither hides the other."""
        if row["current"]:
            return [(row["current"], T.TEXT)]
        if row["state"] in ("failed", "skipped"):
            return [(row["detail"], T.DANGER)]
        lines = []
        if row["note"]:
            lines.append((row["note"], T.TEXT if row["note"] == UPDATING else T.WARNING))
        if row["state"] == "problem":
            return [(row["detail"], T.WARNING)] + lines
        warning = next((text for text in (row["detail"], row["sub"]) if text.startswith("⚠")), None)
        if warning:
            lines.append((warning, T.WARNING))
        return lines or [(row["sub"].strip("()"), T.TEXT_2)]

    @staticmethod
    def _notice_rect(rect):
        return rect.adjusted(29, 5, -7, -5)

    def _paint_notice(self, p, rect, row, base):
        """A line about the folder, not about one photo: in full, on as many lines as it needs."""
        colour = T.WARNING if row["kind"] == "warning" else T.DANGER
        draw_icon(p, rect.left() + 8, rect.top() + 7, "alert", colour, 14)
        p.setFont(sized(base, T.SMALL_PX))
        p.setPen(QColor(colour))
        p.drawText(self._notice_rect(rect), Qt.AlignLeft | Qt.AlignVCenter | Qt.TextWordWrap, row["text"])


def row_warnings(text, reasons=()):
    """Every warning in a photo's row and quality check, in full, for the right panel."""
    after_header = text.partition(")")[2] or text           # "Photo 1  (exposures)"
    parts = [part.strip() for part in re.split(r" · |  —|  (?=⚠)", after_header)]
    found = [part.lstrip("✓✗⚠ ") for part in parts
             if "⚠" in part or part.startswith(KEPT) or any(word in part for word in PROBLEM)]
    return list(dict.fromkeys([*reasons, *(part for part in found if part and not part.startswith("full size (tiled"))]))


# --- folder cards -------------------------------------------------------------

def count_photos(folder, raw_exts, tiff_exts, jpeg_exts, limit=5000):
    """('37 RAW files', ok) for the top level of `folder`; reads names only, never opens a file.

    Returns (text, ok): ok is False when nothing usable is there, so the card can warn.
    Stops after `limit` entries so a huge folder can't stall the window.
    """
    counts = {"RAW": 0, "TIFF": 0, "JPEG": 0}
    try:
        with os.scandir(folder) as entries:
            for n, entry in enumerate(entries):
                if n >= limit:
                    break
                ext = os.path.splitext(entry.name)[1].lower()
                if ext in raw_exts:
                    counts["RAW"] += 1
                elif ext in tiff_exts:
                    counts["TIFF"] += 1
                elif ext in jpeg_exts and not is_own_output(Path(entry.name)):
                    counts["JPEG"] += 1
    except OSError:
        return "Can't read", False
    found = [f"{n} {kind}" for kind, n in counts.items() if n]
    if not found:
        return "No RAW, TIFF or JPEG files here", False
    total = sum(counts.values())
    return f"{' · '.join(found)} file{'s' if total != 1 else ''}", True


def describe_output(folder):
    """What the output card says about where results go; never creates anything."""
    path = Path(folder)
    if not path.exists():
        return "Created when you press Process", True
    try:
        jpegs = sum(1 for e in os.scandir(path) if e.name.lower().endswith((".jpg", ".jpeg")))
    except OSError:
        return "Can't read", False
    return (f"{jpegs} JPEG{'s' if jpegs != 1 else ''} already here" if jpegs else "Empty folder"), True


class FolderCard(QAbstractButton):
    """A button for choosing a folder that also shows it, and a drop target for one.

    It is a button: clicked, setEnabled, setShortcut and focus work as on QPushButton, so the
    window connects it exactly like the old "Choose…" buttons. setText(path) shows a folder
    (the window calls it the same way it set the old path label), and an empty text shows the
    empty state. Dropping a folder, or a file (its folder is used), emits folderDropped(path);
    the window decides what that means. The small button on the right opens the folder in
    File Explorer and does not count as a click on the card.
    """

    folderDropped = Signal(str)
    HEIGHT = 44

    def __init__(self, caption, icon_name, empty_title, empty_hint, disabled_hint="", describe=None,
                 parent=None):
        super().__init__(parent)
        self._caption = caption
        self._icon_name = icon_name
        self._empty_title = empty_title
        self._empty_hint = empty_hint
        self._disabled_hint = disabled_hint or empty_hint
        self._describe = describe            # path -> (meta text, ok)
        self._path = ""
        self._meta = ("", True)
        self._drag = None                    # None, "accept" or "reject" while something is dragged over
        self._hover_open = False
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setAttribute(Qt.WA_Hover, True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(self.HEIGHT)
        self.setAccessibleName(caption)
        self._hover = Tween(self)
        self._press = Tween(self)
        self.pressed.connect(lambda: self._press.to(1.0, motion.PRESS))
        self.released.connect(lambda: self._press.to(0.0, motion.HOVER_IN))

    # The window treats the card as both the button and the path label.
    def setText(self, text):
        self._path = str(text or "")
        self._meta = self._describe(self._path) if (self._path and self._describe) else ("", True)
        self.setAccessibleDescription(self._path or self._empty_title)
        self.setToolTip(f"{self._path}\nClick to choose a different folder, or drop one here."
                        if self._path else self._empty_hint)
        self.update()

    def text(self):
        return self._path

    def refresh(self):
        """Re-read the folder summary (after processing has written files, for example)."""
        self.setText(self._path)

    def sizeHint(self):
        return QSize(250, self.HEIGHT)

    # --- the open-in-Explorer button inside the card ---
    def _open_rect(self):
        if not self._path:
            return QRectF()
        return QRectF(self.width() - 34, (self.height() - 30) / 2, 30, 30)

    def hitButton(self, pos):
        return self.rect().contains(pos) and not self._open_rect().contains(QPointF(pos))

    def event(self, event):
        # The small button gets its own tooltip; the rest of the card keeps the card's.
        if event.type() == QEvent.ToolTip and self._open_rect().contains(QPointF(event.pos())):
            QToolTip.showText(event.globalPos(), "Open in File Explorer", self)
            return True
        return super().event(event)

    def mouseMoveEvent(self, event):
        over = self._open_rect().contains(event.position())
        if over != self._hover_open:
            self._hover_open = over
            self.setCursor(Qt.PointingHandCursor)
            self.update()
        super().mouseMoveEvent(event)

    def enterEvent(self, event):
        if self.isEnabled():
            self._hover.to(1.0, motion.HOVER_IN)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hover_open = False
        self._hover.to(0.0, motion.HOVER_OUT)
        self.update()
        super().leaveEvent(event)

    def changeEvent(self, event):
        if event.type() == QEvent.EnabledChange and not self.isEnabled():
            self._hover.set(0.0)
        super().changeEvent(event)

    def mouseReleaseEvent(self, event):
        if (event.button() == Qt.LeftButton and self.isEnabled()
                and self._open_rect().contains(event.position()) and Path(self._path).is_dir()):
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._path))
        super().mouseReleaseEvent(event)

    # --- drag and drop ---
    @staticmethod
    def _dropped_folder(mime):
        """The folder a drag refers to: the folder itself, or the folder a dropped file is in."""
        if not mime.hasUrls():
            return None
        urls = [u for u in mime.urls() if u.isLocalFile()]
        if not urls:
            return None
        path = Path(urls[0].toLocalFile())
        if path.is_dir():
            return path
        return path.parent if path.is_file() else None

    def dragEnterEvent(self, event):
        folder = self._dropped_folder(event.mimeData())
        self._drag = "accept" if folder is not None else "reject"
        if folder is not None:
            event.acceptProposedAction()
        else:
            event.ignore()
        self.update()

    def dragLeaveEvent(self, event):
        self._drag = None
        self.update()

    def dropEvent(self, event):
        folder = self._dropped_folder(event.mimeData())
        self._drag = None
        self.update()
        if folder is not None:
            event.acceptProposedAction()
            self.folderDropped.emit(str(folder))

    # --- painting ---
    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        enabled, filled = self.isEnabled(), bool(self._path)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        line = QColor(T.ACCENT if self._drag == "accept" or self.hasFocus() else T.BORDER)
        p.setPen(QPen(line, 1, Qt.SolidLine if filled or self._drag else Qt.DashLine))
        p.setBrush(blend(blend(T.RAISED, T.HOVER, self._hover.value if enabled else 0.0), T.PRESSED, self._press.value))
        p.drawRoundedRect(rect, T.RADIUS, T.RADIUS)
        right = rect.right() - 10
        if filled:
            box = self._open_rect()
            if self._hover_open:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(T.PRESSED))
                p.drawRoundedRect(box, T.RADIUS, T.RADIUS)
            draw_icon(p, box.center().x() - 8, box.center().y() - 8, "external", T.TEXT if self._hover_open else T.TEXT_2)
            right = box.left() - 6

        meta, ok = self._meta
        if self._drag == "accept":
            title, sub = "Drop to use this folder", self._caption
        elif filled:
            title, sub = Path(self._path).name or self._path, f"{self._caption} · {meta}" if meta else self._caption
        else:
            title, sub = self._empty_title, self._empty_hint if enabled else self._disabled_hint
        x, width = 10, right - 10
        bold, small = QFont(self.font()), QFont(self.font())
        bold.setPointSizeF(pt(14.5))
        bold.setWeight(QFont.DemiBold)
        small.setPointSizeF(pt(13.5))
        p.setFont(bold)
        p.setPen(QColor(T.TEXT if enabled or filled else T.TEXT_OFF))
        p.drawText(QRectF(x, 5, width, 17), Qt.AlignLeft | Qt.AlignVCenter,
                   QFontMetrics(bold).elidedText(title, Qt.ElideMiddle, int(width)))
        p.setFont(small)
        p.setPen(QColor(T.TEXT_2 if ok else T.WARNING))
        p.drawText(QRectF(x, 22, width, 17), Qt.AlignLeft | Qt.AlignVCenter,
                   QFontMetrics(small).elidedText(sub, Qt.ElideRight, int(width)))


# --- pipeline: the steps one bracket goes through -------------------------------

# (step id, module, what it does). The ids match what FuseWorker and fuse_to_image report.
PIPELINE_STEPS = (
    ("memory", "IronCore", "Memory check"),
    ("read", "ChromaRaw", "Read RAW frames"),
    ("align", "LumaMerge", "Align frames"),
    ("merge", "LumaMerge", "Merge exposures"),
    ("straighten", "TrueVertical", "Straighten verticals"),
    ("enhance", "Enhance", "Contrast, colour and save"),
    ("scene", "SceneSense", "Recognise the scene"),
    ("sky", "AeroSwap", "Replace sky"),
    ("web", "DataShield", "Web export"),
    ("tone", "ToneSync", "Match tone across the shoot"),
)
WORK_WORDS = {"memory": "Checking", "read": "Reading files", "align": "Lining up", "merge": "Merging",
              "straighten": "Straightening", "enhance": "Setting colour", "scene": "Finding the room",
              "sky": "Checking the sky", "web": "Saving", "tone": "Matching"}
# The reports that belong to each of the nine modules, in the order of the module bar.
MODULES = (("read",), ("memory",), ("align", "merge"), ("straighten",), ("enhance",), ("scene",), ("sky",), ("tone",), ("web",))
SCENE_ROLE = Qt.UserRole + 4
QUALITY_ROLE = Qt.UserRole + 3  # list-row data: (quality gate verdict, [reasons in plain words])
THUMB_ROLE = Qt.UserRole + 5     # list-row data: the photo's small picture (QPixmap)
STEPS_ROLE = Qt.UserRole + 2    # list-row data: (statuses in PIPELINE_STEPS order, current-step text)

def modules_done(statuses):
    """How many of the nine modules have ended for a photo; `statuses` are in PIPELINE_STEPS order."""
    ended = {sid for (sid, _m, _n), status in zip(PIPELINE_STEPS, statuses)
             if status in ("done", "skipped", "failed", "waiting")}
    return sum(ended.issuperset(reports) for reports in MODULES)


def new_pipeline_record(now):
    """An empty record of one bracket's run: every step pending."""
    return {"t0": now, "t1": None, "ok": None,
            "steps": {sid: {"status": "pending", "note": "", "t0": None, "secs": None}
                      for sid, _m, _n in PIPELINE_STEPS}}


def update_pipeline_record(record, step, status, note, now):
    """Apply one step_changed report to a record; returns the record."""
    entry = record["steps"].get(step)
    if entry is None:
        return record
    if status == "running":
        if entry["t0"] is None:
            entry["t0"] = now
    elif status in ("done", "failed", "skipped") and entry["t0"] is not None:
        entry["secs"] = now - entry["t0"]
    entry["status"] = status
    if note or status != "running":
        entry["note"] = note
    return record


def pipeline_summary(record):
    """(statuses in step order, one-line text for the list row) for a record."""
    statuses = tuple(record["steps"][sid]["status"] for sid, _m, _n in PIPELINE_STEPS)
    for n, (sid, module, name) in enumerate(PIPELINE_STEPS, 1):
        entry = record["steps"][sid]
        if entry["status"] == "running":
            note = f" ({entry['note']})" if entry["note"] else ""
            return statuses, f"Step {n} of {len(PIPELINE_STEPS)} · {module}: {name}{note}"
    return statuses, ""
