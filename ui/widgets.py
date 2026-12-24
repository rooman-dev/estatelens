"""
ui/widgets.py — small presentation widgets for the EstateLens window.

Everything here only draws. No widget reads files, runs processing or changes
what a signal means: ToggleSwitch is still a QCheckBox (isChecked, toggled,
setEnabled all behave the same), BracketList is still a QListWidget, and
BracketDelegate only decides how a row's existing text is painted.

Icons are simple 24 px line drawings in the Lucide style (stroke 1.75, round
caps), drawn for this app and recoloured at runtime, so no image files ship.
"""

import math
import os
import time
from pathlib import Path

from PySide6.QtCore import (
    QByteArray, QEasingCurve, QEvent, QPoint, QPointF, QRectF, QSize, Qt, QTimer, QUrl, QVariantAnimation, Signal,
)
from PySide6.QtGui import (
    QColor, QDesktopServices, QFont, QFontMetrics, QIcon, QLinearGradient, QPainter, QPainterPath, QPen,
    QPixmap,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QAbstractButton, QCheckBox, QFrame, QHBoxLayout, QLabel, QListWidget, QProgressBar, QPushButton,
    QSizePolicy, QStyle, QStyledItemDelegate, QToolTip, QWidget,
)

from core.prototype import is_own_output
from ui import motion
from ui.motion import EASE, EASE_IO, Tween, blend
from ui.style import T, display_font, label_font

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


def _svg(name, colour):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
            f'stroke="{colour}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" '
            f'color="{colour}">{_ICON_PATHS[name].replace("currentColor", colour)}</svg>')


def icon_pixmap(name, colour=T.TEXT, size=16, ratio=2.0):
    """One icon as a HiDPI pixmap, `size` logical pixels square."""
    pixmap = QPixmap(round(size * ratio), round(size * ratio))
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    QSvgRenderer(QByteArray(_svg(name, colour).encode())).render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(ratio)
    return pixmap


def icon(name, colour=T.TEXT, size=16):
    """QIcon with a dimmed version for disabled buttons."""
    result = QIcon()
    result.addPixmap(icon_pixmap(name, colour, size), QIcon.Normal)
    result.addPixmap(icon_pixmap(name, T.TEXT_OFF, size), QIcon.Disabled)
    return result


def app_logo(size=28, ratio=2.0):
    """The EstateLens mark: a roof line over three stacked exposures, on the accent colour."""
    pixmap = QPixmap(round(size * ratio), round(size * ratio))
    pixmap.fill(Qt.transparent)
    pixmap.setDevicePixelRatio(ratio)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(T.ACCENT))
    p.drawRoundedRect(QRectF(0, 0, size, size), size * 0.26, size * 0.26)
    s = size / 28.0
    ink = QColor(T.ACCENT_INK)                          # dark ink on gold, like the Process button
    pen = QPen(ink, 2.1 * s, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    roof = QPainterPath(QPointF(6 * s, 13 * s))
    roof.lineTo(14 * s, 6.5 * s)
    roof.lineTo(22 * s, 13 * s)
    p.drawPath(roof)
    for i, alpha in enumerate((255, 170, 95)):         # three exposures, fading out
        ink.setAlpha(alpha)
        pen.setColor(ink)
        p.setPen(pen)
        y = (14.5 + i * 3.6) * s
        p.drawLine(QPointF(9 * s, y), QPointF(19 * s, y))
    p.end()
    return pixmap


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
    """Small uppercase heading for a panel section (SOURCE, PROCESSING, ...)."""
    label = QLabel(text.upper())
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
    "2 / 5 brackets" while the bar itself stays a thin line. Behaves exactly like QProgressBar."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ranged = False                       # no real range until the first scan sets one
        self._shown = Tween(self)                 # the fill glides to the new value

    def _fraction(self):
        span = self.maximum() - self.minimum()
        if span <= 0 or self.value() < self.minimum():     # value() is -1 before anything is set
            return 0.0
        return min(1.0, (self.value() - self.minimum()) / span)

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
        h = min(6.0, self.height())
        track = QRectF(0, (self.height() - h) / 2, self.width(), h)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(T.RAISED))
        p.drawRoundedRect(track, h / 2, h / 2)
        share = max(0.0, min(1.0, self._shown.value))
        if share <= 0:
            return
        fill = QRectF(track.left(), track.top(), max(h, track.width() * share), h)
        grad = QLinearGradient(fill.topLeft(), fill.topRight())
        grad.setColorAt(0, QColor(T.ACCENT_PRESSED))
        grad.setColorAt(1, QColor(T.ACCENT_HOVER))
        p.setBrush(grad)
        p.drawRoundedRect(fill, h / 2, h / 2)

    def label_text(self):
        return self.text() if self.ranged and self.maximum() > 0 else ""


# --- toggle switch --------------------------------------------------------------

class ToggleSwitch(QCheckBox):
    """A QCheckBox painted as an on/off switch, label on the left, switch on the right.

    It is still a QCheckBox: isChecked(), setChecked(), toggled and setEnabled()
    are untouched, so code that used the checkbox works unchanged.
    """

    TRACK_W, TRACK_H = 34, 18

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
        off = blend(T.PRESSED, T.HOVER, hover) if self._pos < 1 else QColor(T.PRESSED)
        on = blend(T.ACCENT, T.ACCENT_HOVER, hover)
        p.setPen(QPen(blend(T.BORDER_STRONG, T.TEXT_OFF, hover), 1) if self._pos < 0.5 else Qt.NoPen)
        p.setBrush(blend(off, on, self._pos))
        p.drawRoundedRect(track, self.TRACK_H / 2, self.TRACK_H / 2)

        if self.hasFocus():
            p.setPen(QPen(QColor(T.ACCENT_TEXT), 2))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(track.adjusted(-3, -3, 3, 3), self.TRACK_H / 2 + 3, self.TRACK_H / 2 + 3)

        # Knob: slides with the state, and stretches towards the middle while the mouse is held.
        d = self.TRACK_H - 6
        stretch = 5 * self._press.value
        kx = x + 3 + (self.TRACK_W - d - 6) * self._pos - stretch * self._pos
        p.setPen(Qt.NoPen)
        p.setBrush(blend(T.TEXT_2, T.ACCENT_INK, self._pos))      # dark knob on gold
        p.drawRoundedRect(QRectF(kx, y + 3, d + stretch, d), d / 2, d / 2)


# --- buttons and tabs that move ---------------------------------------------------

class AnimatedButton(QPushButton):
    """A QPushButton painted by hand as a pill, so hover and press can move.

    Still a QPushButton: clicked, setText, setIcon, setEnabled, setShortcut and the
    "danger" property behave as before. Variants, after the reference site's buttons:
      "primary"  gold pill with dark ink and a soft gold glow (Process);
                 setProperty("danger", True) turns it red (Cancel)
      "tool"     glassy pill: 4 % white fill, faint gold outline (the sky tools)
      "ghost"    gold text only, a soft fill on hover (Follow live)
    Hover lifts the button 2 px and nudges a trailing arrow 3 px to the right; pressing
    sinks it and shrinks it to 98 %. The leading icon is QPushButton's own icon().
    """

    PAD = {"primary": 22, "tool": 12, "ghost": 12}
    HEIGHT = {"primary": 40, "tool": 34, "ghost": 32}
    MARGIN = {"primary": 7, "tool": 3, "ghost": 2}      # room above/below to lift, sink and glow

    def __init__(self, text="", parent=None, variant="tool", trailing=None):
        super().__init__(text, parent)
        self.variant = variant
        self._trailing = trailing
        self._hover = Tween(self)
        self._press = Tween(self)
        self._danger = Tween(self)
        self.setAttribute(Qt.WA_Hover, True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)          # focus ring for keyboard users only
        self.pressed.connect(lambda: self._press.to(1.0, motion.PRESS))
        self.released.connect(lambda: self._press.to(0.0, motion.HOVER_IN))

    def set_trailing(self, name):
        """An icon after the text (an arrow on the main button), or None."""
        self._trailing = name
        self.updateGeometry()
        self.update()

    def _font(self):
        font = QFont(self.font())
        font.setFamilies(T.FONT_DISPLAY if self.variant == "primary" else T.FONT_FAMILIES)
        font.setPixelSize(14 if self.variant == "primary" else 12)
        font.setWeight(QFont.Bold if self.variant != "tool" else QFont.DemiBold)
        return font

    def _extras(self):
        return (24 if not self.icon().isNull() else 0) + (24 if self._trailing else 0)

    def sizeHint(self):
        fm = QFontMetrics(self._font())
        width = fm.horizontalAdvance(self.text()) + 2 * self.PAD[self.variant] + self._extras() + 4
        return QSize(width, self.HEIGHT[self.variant] + 2 * self.MARGIN[self.variant])

    def minimumSizeHint(self):
        return self.sizeHint()

    def event(self, event):
        kind = event.type()
        if kind == QEvent.HoverEnter:
            self._hover.to(1.0, motion.HOVER_IN)
        elif kind == QEvent.HoverLeave:
            self._hover.to(0.0, motion.HOVER_OUT)
        elif kind == QEvent.DynamicPropertyChange and bytes(event.propertyName()) == b"danger":
            self._danger.to(1.0 if self.property("danger") else 0.0, motion.PANEL)
        return super().event(event)

    def changeEvent(self, event):
        if event.type() == QEvent.EnabledChange and not self.isEnabled():
            self._hover.set(0.0)
            self._press.set(0.0)
        super().changeEvent(event)

    def _colours(self, h, pr):
        """(fill, border or None, text, glow or None) for the current hover/press/danger mix."""
        if not self.isEnabled():
            if self.variant == "ghost":
                return None, None, QColor(T.TEXT_OFF), None
            return QColor(T.RAISED), QColor(T.BORDER), QColor(T.TEXT_OFF), None
        if self.variant == "primary":
            gold = blend(blend(T.ACCENT, T.ACCENT_HOVER, h), T.ACCENT_PRESSED, pr)
            red = blend(blend(T.DANGER_SOLID, "#C9463B", h), "#A3322A", pr)
            d = self._danger.value
            glow = blend(T.ACCENT_GLOW, T.DANGER_SOLID, d)
            return blend(gold, red, d), None, blend(T.ACCENT_INK, "#FFFFFF", d), glow
        if self.variant == "ghost":
            soft = QColor(T.ACCENT_SOFT)
            soft.setAlphaF(min(1.0, 0.9 * h + 0.1 * pr))
            return soft, None, blend(T.ACCENT_TEXT, T.ACCENT_HOVER, h), None
        fill = QColor(255, 255, 255, round(10 + 12 * h + 10 * pr))           # 4 % -> 9 % white
        border = QColor(T.ACCENT)
        border.setAlphaF(0.22 + 0.2 * h)
        return fill, border, blend(T.TEXT_2, T.TEXT, h), None

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        enabled = self.isEnabled()
        h = self._hover.value if enabled else 0.0
        pr = self._press.value if enabled else 0.0
        m = self.MARGIN[self.variant]
        body = QRectF(self.rect()).adjusted(1, m, -1, -m)
        radius = body.height() / 2
        fill, border, text, glow = self._colours(h, pr)

        # The glow under the main button: a few stacked, fading pills (Qt has no cheap blur).
        if glow is not None:
            for spread, alpha in ((-5, 0.16), (-3, 0.12), (-1, 0.08), (1, 0.05), (3, 0.03)):
                shade = QColor(glow)
                shade.setAlphaF(alpha * (0.6 + 0.6 * h) * (1 - 0.5 * pr))
                p.setPen(Qt.NoPen)
                p.setBrush(shade)
                lift = 4 + 2 * h
                r = body.adjusted(-spread + 6, lift - spread, spread - 6, lift + spread)
                p.drawRoundedRect(r, r.height() / 2, r.height() / 2)

        # Lift 2 px on hover; sink and shrink on press.
        p.translate(0, -2.0 * h + 1.0 * pr)
        scale = 1 - 0.02 * pr
        c = body.center()
        p.translate(c)
        p.scale(scale, scale)
        p.translate(-c)

        if fill is not None:
            p.setPen(QPen(border, 1) if border is not None else Qt.NoPen)
            p.setBrush(fill)
            p.drawRoundedRect(body.adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)

        if self.hasFocus():
            ring = QColor(T.ACCENT_INK if self.variant == "primary" and not self.property("danger") else T.ACCENT)
            p.setPen(QPen(ring, 2))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(body.adjusted(2.5, 2.5, -2.5, -2.5), radius - 2.5, radius - 2.5)

        # Leading icon, text, trailing arrow: centred together.
        font = self._font()
        p.setFont(font)
        fm = QFontMetrics(font)
        lead = not self.icon().isNull()
        room = body.width() - 2 * self.PAD[self.variant] - self._extras()
        label = fm.elidedText(self.text(), Qt.ElideRight, int(max(10, room)))
        content = fm.horizontalAdvance(label) + self._extras()
        x = body.center().x() - content / 2
        if lead:
            mode = QIcon.Normal if enabled else QIcon.Disabled
            p.drawPixmap(QPointF(x, body.center().y() - 8),
                         self.icon().pixmap(QSize(16, 16), self.devicePixelRatioF(), mode))
            x += 24
        p.setPen(text)
        text_w = fm.horizontalAdvance(label)
        p.drawText(QRectF(x, body.top(), text_w + 2, body.height()), Qt.AlignLeft | Qt.AlignVCenter, label)
        if self._trailing:
            p.drawPixmap(QPointF(x + text_w + 8 + 3 * h, body.center().y() - 8),
                         icon_pixmap(self._trailing, text.name(), 16))


class SegmentBar(QWidget):
    """A row of checkable buttons on a pill track, with a gold pill behind the checked one.

    The buttons stay ordinary QPushButtons (add them with add_button and group them in a
    QButtonGroup as before); this widget only paints the track and slides the pill to
    whichever button is checked.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._buttons = []
        self._pos = Tween(self, curve=EASE_IO)     # fractional index of the checked button
        self._row = QHBoxLayout(self)
        self._row.setContentsMargins(4, 4, 4, 4)
        self._row.setSpacing(4)

    def add_button(self, button):
        index = len(self._buttons)
        self._buttons.append(button)
        self._row.addWidget(button, 1)
        button.toggled.connect(lambda on, i=index: on and self._slide_to(i))
        button.installEventFilter(self)
        if button.isChecked():
            self._pos.set(index)

    def _slide_to(self, index):
        if self.isVisible():
            self._pos.to(float(index), motion.SLIDE)
        else:
            self._pos.set(float(index))

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.FocusIn, QEvent.FocusOut):
            self.update()
        return False

    def _pill(self):
        if not self._buttons:
            return QRectF()
        pos = max(0.0, min(len(self._buttons) - 1.0, self._pos.value))
        lo, hi = int(math.floor(pos)), int(math.ceil(pos))
        a, b = QRectF(self._buttons[lo].geometry()), QRectF(self._buttons[hi].geometry())
        t = pos - lo
        return QRectF(a.x() + (b.x() - a.x()) * t, a.y(), a.width() + (b.width() - a.width()) * t, a.height())

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        track = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(QColor(T.BORDER), 1))
        p.setBrush(QColor(T.APP))
        p.drawRoundedRect(track, track.height() / 2, track.height() / 2)
        pill = self._pill()
        if not pill.isNull():
            glow = QColor(T.ACCENT_GLOW)
            glow.setAlphaF(0.18)
            p.setPen(Qt.NoPen)
            p.setBrush(glow)
            p.drawRoundedRect(pill.adjusted(2, 3, -2, 3), pill.height() / 2, pill.height() / 2)
            p.setBrush(QColor(T.ACCENT))
            p.drawRoundedRect(pill, pill.height() / 2, pill.height() / 2)
        for button in self._buttons:
            if button.hasFocus():
                p.setPen(QPen(QColor(T.ACCENT_HOVER), 2))
                p.setBrush(Qt.NoBrush)
                r = QRectF(button.geometry()).adjusted(1, 1, -1, -1)
                p.drawRoundedRect(r, r.height() / 2, r.height() / 2)

# --- bracket list -------------------------------------------------------------

class BracketList(QListWidget):
    """The bracket list, with a friendly empty state instead of a blank panel."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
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
        p.drawPixmap(cx - 18, cy - 18, icon_pixmap("layers", T.TEXT_3, 36))
        title = QFont(self.font())
        title.setPixelSize(13)
        title.setWeight(QFont.DemiBold)
        p.setFont(title)
        p.setPen(QColor(T.TEXT))
        p.drawText(QRectF(16, cy + 28, area.width() - 32, 20), Qt.AlignHCenter, "No brackets yet")
        body = QFont(self.font())
        body.setPixelSize(12)
        p.setFont(body)
        p.setPen(QColor(T.TEXT_3))
        p.drawText(QRectF(24, cy + 52, area.width() - 48, 60), Qt.AlignHCenter | Qt.TextWordWrap,
                   "Choose a folder of RAW, TIFF or JPEG exposure brackets to get started.")


UPDATING = "Updating…"                          # row note while a slider change is applied


class BracketDelegate(QStyledItemDelegate):
    """Paints the rows MainWindow adds, without changing their text or data.

    MainWindow still writes plain text into each row ("Bracket 2  (-2 EV, 0 EV)  — ✓ out.jpg · web ✓").
    This delegate reads that text and lays it out: a title with a status pill, the exposures
    underneath, and the result line under that. File rows are drawn small and indented; warning
    and error rows get their colour and an icon. Hovering a row shows its full text.
    """

    PAD = 10
    COMPARE_W, COMPARE_H = 96, 26
    sceneClicked = Signal(int)

    def _scene_rect(self, rect):
        return QRectF(rect.left() + 14, rect.bottom() - 29, rect.width() - 24, 23)

    compareClicked = Signal(int)        # bracket index: its Compare button was clicked

    def _compare_rect(self, rect, row):
        """Where a finished bracket's Compare button sits; rect is the row's rounded card."""
        if row.get("kind") != "header" or row.get("state") not in ("done", "problem"):
            return QRectF()
        inner = rect.adjusted(self.PAD + 4, 9, -self.PAD, -8)
        line_top = inner.top() + 39 + (12 if row["steps"] else 0) + (18 if row["note"] else 0)
        return QRectF(inner.right() - self.COMPARE_W, line_top, self.COMPARE_W, self.COMPARE_H)

    def compare_rect_for(self, option_rect, index):
        return self._compare_rect(QRectF(option_rect).adjusted(6, 1, -6, -1), self._parse(index))

    def editorEvent(self, event, model, option, index):
        kind = event.type()
        if kind in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease, QEvent.MouseButtonDblClick):
            card = QRectF(option.rect).adjusted(6, 1, -6, -1)
            if (event.button() == Qt.LeftButton and index.data(SCENE_ROLE)
                    and self._scene_rect(card).contains(event.position())):
                if kind == QEvent.MouseButtonRelease:
                    self.sceneClicked.emit(int(index.data(Qt.UserRole)))
                return True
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
            issues = [part for part in parts if "failed" in part or "couldn't" in part or "didn't finish" in part]
            detail = "⚠ " + " · ".join(issues + [part for part in parts if part not in issues]).lstrip("⚠ ")
        # An outdoor photo that kept its old sky: the reason gets its own line, because after the
        # long file name, or beside the Compare button, it would be cut off.
        parts = detail.split(" · ")
        kept = [part for part in parts if part.startswith(
            ("sky kept: mask unsure", "sky kept: scene unsure", "adjustment not applied",
             "This sky may not match", UPDATING))]
        if kept:
            detail = " · ".join(part for part in parts if part not in kept)
        steps, current = index.data(STEPS_ROLE) or ((), "")
        return {"kind": "header", "title": title.strip(), "sub": detail_line, "state": state, "detail": detail,
                "note": " · ".join(kept),
                "steps": steps, "current": current if state == "working" else "",
                "quality": quality, "scene": index.data(SCENE_ROLE)}

    def sizeHint(self, option, index):
        row = self._parse(index)
        width = option.rect.width() or 280
        if row["kind"] == "file":
            return QSize(width, 24)
        if row["kind"] in ("warning", "error"):
            return QSize(width, 34)
        height = 54 + (29 if row["scene"] else 0)
        if row["steps"]:
            height += 12                       # the step strip
        if row["note"]:
            height += 18
        if row["detail"] or row["current"]:
            height += 18
        if row["state"] in ("done", "problem"):
            height += 10                       # room for the Compare button
        return QSize(width, height)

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
        rect = QRectF(option.rect).adjusted(6, 1, -6, -1)
        selected = bool(option.state & QStyle.State_Selected)
        level_of = getattr(option.widget, "hover_level", None)
        hover = level_of(index.row()) if level_of else (1.0 if option.state & QStyle.State_MouseOver else 0.0)
        if selected or hover > 0:
            p.setPen(Qt.NoPen)
            if selected:
                p.setBrush(blend(T.ACCENT_SOFT, "#3A2F1D", hover * 0.6))
            else:
                ground = QColor(T.RAISED)
                ground.setAlphaF(hover)
                p.setBrush(ground)
            p.drawRoundedRect(rect, T.RADIUS, T.RADIUS)
        if selected:
            p.setBrush(QColor(T.ACCENT_TEXT))
            p.drawRoundedRect(QRectF(rect.left(), rect.top() + 6, 3, rect.height() - 12), 1.5, 1.5)

        base = QFont(option.font)
        kind = row["kind"]
        if kind == "file":
            self._paint_file(p, rect, row, base)
        elif kind in ("warning", "error"):
            self._paint_notice(p, rect, row, base)
        else:
            hover_of = getattr(option.widget, "compare_hover", None)
            self._button_hover = hover_of(index.row()) if hover_of else 0.0
            self._paint_header(p, rect, row, base)
        p.restore()

    def _paint_file(self, p, rect, row, base):
        font = QFont(base)
        font.setPixelSize(12)
        p.setFont(font)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(T.BORDER_STRONG))
        p.drawEllipse(QPointF(rect.left() + 22, rect.center().y()), 2.2, 2.2)
        p.setPen(QColor(T.TEXT_2))
        text_rect = rect.adjusted(32, 0, -self.PAD, 0)
        p.drawText(text_rect, Qt.AlignVCenter | Qt.AlignLeft,
                   QFontMetrics(font).elidedText(row["text"], Qt.ElideMiddle, int(text_rect.width())))

    def _paint_notice(self, p, rect, row, base):
        colour = T.WARNING if row["kind"] == "warning" else T.DANGER
        p.drawPixmap(int(rect.left() + self.PAD), int(rect.center().y() - 7), icon_pixmap("alert", colour, 14))
        font = QFont(base)
        font.setPixelSize(12)
        p.setFont(font)
        p.setPen(QColor(colour))
        text_rect = rect.adjusted(self.PAD + 22, 0, -self.PAD, 0)
        p.drawText(text_rect, Qt.AlignVCenter | Qt.AlignLeft,
                   QFontMetrics(font).elidedText(row["text"], Qt.ElideRight, int(text_rect.width())))

    _PILLS = {
        "ready": ("Ready", T.TEXT_2, T.HOVER),
        "working": ("Working", T.ACCENT_TEXT, T.ACCENT_SOFT),
        "done": ("Done", T.SUCCESS, T.SUCCESS_SOFT),
        "problem": ("Done with problems", T.WARNING, T.WARNING_SOFT),
        "failed": ("Failed", T.DANGER, T.DANGER_SOFT),
        "skipped": ("Skipped", T.TEXT_2, T.HOVER),
    }
    _QUALITY = {
        "ok": ("OK", T.SUCCESS, T.SUCCESS_SOFT),
        "warn": ("Warning", T.WARNING, T.WARNING_SOFT),
        "reject": ("Rejected", T.DANGER, T.DANGER_SOFT),
    }

    @staticmethod
    def _paint_pill(p, style, right, top, font):
        """One rounded tag ending at `right`; returns its width."""
        label, fg, bg = style
        width = QFontMetrics(font).horizontalAdvance(label) + 16
        pill = QRectF(right - width, top, width, 18)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(bg))
        p.drawRoundedRect(pill, 9, 9)
        p.setFont(font)
        p.setPen(QColor(fg))
        p.drawText(pill, Qt.AlignCenter, label)
        return width

    def _paint_header(self, p, rect, row, base):
        inner = rect.adjusted(self.PAD + 4, 9, -self.PAD, -8)

        if row["scene"]:
            tag = self._scene_rect(rect)
            p.setBrush(QColor(T.HOVER))
            p.setPen(Qt.NoPen)
            p.drawRoundedRect(tag, 5, 5)
            p.setFont(label_font(12, base))
            p.setPen(QColor(T.ACCENT_TEXT))
            p.drawText(tag.adjusted(8, 0, -20, 0), Qt.AlignLeft | Qt.AlignVCenter, row["scene"])
            p.setPen(QPen(QColor(T.ACCENT_TEXT), 1.5))
            c = QPointF(tag.right() - 13, tag.center().y())
            p.drawLine(c + QPointF(-4, -2), c + QPointF(0, 2))
            p.drawLine(c + QPointF(0, 2), c + QPointF(4, -2))

        # Status pill, top right.
        pill_font = QFont(base)
        pill_font.setPixelSize(11)
        pill_font.setWeight(QFont.Bold)
        pill_w = self._paint_pill(p, self._PILLS[row["state"]], inner.right(), inner.top(), pill_font)
        # The quality gate's verdict sits under it, at the end of the exposures line.
        quality = self._QUALITY.get(row["quality"])
        quality_w = self._paint_pill(p, quality, inner.right(), inner.top() + 20, pill_font) + 8 if quality else 0

        # Title.
        title_font = display_font(14, QFont.Bold, base)
        p.setFont(title_font)
        p.setPen(QColor(T.TEXT))
        p.drawText(QRectF(inner.left(), inner.top(), inner.width() - pill_w - 8, 18),
                   Qt.AlignVCenter | Qt.AlignLeft, row["title"])

        # Exposures (and any per-bracket warning), then the result line.
        small = QFont(base)
        small.setPixelSize(12)
        fm = QFontMetrics(small)
        p.setFont(small)
        p.setPen(QColor(T.TEXT_2))
        sub_w = inner.width() - quality_w
        p.drawText(QRectF(inner.left(), inner.top() + 21, sub_w, 16), Qt.AlignVCenter | Qt.AlignLeft,
                   fm.elidedText(row["sub"], Qt.ElideRight, int(sub_w)))
        line_top = inner.top() + 39
        if row["steps"]:
            # One segment per pipeline step, coloured by how that step went.
            gap, count = 3.0, len(row["steps"])
            seg_w = (inner.width() - gap * (count - 1)) / count
            p.setPen(Qt.NoPen)
            for n, status in enumerate(row["steps"]):
                p.setBrush(QColor(_STEP_COLOURS.get(status, _STEP_COLOURS["pending"])[0]
                                  if status != "pending" else T.HOVER))
                p.drawRoundedRect(QRectF(inner.left() + n * (seg_w + gap), inner.top() + 42, seg_w, 4), 2, 2)
            line_top += 12
        if row["note"]:
            p.setPen(QColor(T.ACCENT_TEXT if row["note"] == UPDATING else T.WARNING))
            p.drawText(QRectF(inner.left(), line_top, inner.width(), 16), Qt.AlignVCenter | Qt.AlignLeft,
                       fm.elidedText(row["note"], Qt.ElideRight, int(inner.width())))
            line_top += 18
        text = row["current"] or row["detail"]
        button = self._compare_rect(rect, row)
        text_w = inner.width() - (button.width() + 10 if not button.isNull() else 0)
        if text:
            # TEXT_2, not TEXT_3: on a selected row TEXT_3 drops below 4.5:1 contrast.
            p.setPen(QColor(T.ACCENT_TEXT if row["current"] else
                            T.DANGER if row["state"] in ("failed", "skipped") else
                            T.WARNING if row["state"] == "problem" else T.TEXT_2))
            if not button.isNull():
                line_top = button.center().y() - 8      # on one line with the button
            p.drawText(QRectF(inner.left(), line_top, text_w, 16), Qt.AlignVCenter | Qt.AlignLeft,
                       fm.elidedText(text, Qt.ElideRight, int(text_w)))
        if not button.isNull():
            self._paint_compare(p, button, base)

    def _paint_compare(self, p, button, base):
        """The Compare pill: gold outline at rest, solid gold with dark ink on hover."""
        h = getattr(self, "_button_hover", 0.0)
        body = button.translated(0, -1.0 * h)
        p.setPen(QPen(blend(T.ACCENT_PRESSED, T.ACCENT, h), 1))
        p.setBrush(blend(T.ACCENT_SOFT, T.ACCENT, h))
        p.drawRoundedRect(body.adjusted(0.5, 0.5, -0.5, -0.5), body.height() / 2, body.height() / 2)
        ink = blend(T.ACCENT_TEXT, T.ACCENT_INK, h)
        font = QFont(base)
        font.setPixelSize(12)
        font.setWeight(QFont.Bold)
        p.setFont(font)
        label_w = QFontMetrics(font).horizontalAdvance("Compare")
        x = body.center().x() - (label_w + 20) / 2
        p.drawPixmap(QPointF(x, body.center().y() - 7), icon_pixmap("compare", ink.name(), 14))
        p.setPen(ink)
        p.drawText(QRectF(x + 20, body.top(), label_w + 2, body.height()), Qt.AlignLeft | Qt.AlignVCenter, "Compare")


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
    """A large clickable card for choosing a folder, and a drop target for one.

    It is a button: clicked, setEnabled, setShortcut and focus work as on QPushButton, so the
    window connects it exactly like the old "Choose…" buttons. setText(path) shows a folder
    (the window calls it the same way it set the old path label), and an empty text shows the
    empty state. Dropping a folder, or a file (its folder is used), emits folderDropped(path);
    the window decides what that means. The small button on the right opens the folder in
    File Explorer and does not count as a click on the card.
    """

    folderDropped = Signal(str)
    HEIGHT = 100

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
        self._hover = Tween(self)                  # lifts the card 2 px with a soft shadow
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
        return QSize(260, self.HEIGHT)

    # --- the open-in-Explorer button inside the card ---
    def _open_rect(self):
        if not self._path:
            return QRectF()
        return QRectF(self.width() - 12 - 30, (self.height() - 30) / 2, 30, 30)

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
        enabled = self.isEnabled()
        h = self._hover.value if enabled else 0.0
        pr = self._press.value if enabled else 0.0
        ring = h * (0.0 if self._hover_open else 1.0)     # the border lights up, except over the open button
        filled = bool(self._path)
        rect = QRectF(self.rect()).adjusted(1, 4, -1, -4)

        # A soft shadow that grows as the card lifts.
        if h > 0.01 and self._drag is None:
            p.setPen(Qt.NoPen)
            for spread, alpha in ((0, 60), (2, 30), (4, 14)):
                p.setBrush(QColor(0, 0, 0, round(alpha * h * (1 - 0.5 * pr))))
                p.drawRoundedRect(rect.adjusted(-spread + 1, 2 - spread / 2, spread - 1, 1 + spread / 2),
                                  T.RADIUS_LG + spread, T.RADIUS_LG + spread)
        p.translate(0, -3.0 * h + 1.5 * pr)          # the reference's cards rise 3 px

        # Card ground and border: solid when a folder is set, dashed while empty.
        if self._drag == "accept":
            ground, border, style = QColor(T.ACCENT_SOFT), QColor(T.ACCENT_TEXT), Qt.SolidLine
        elif filled:
            ground = blend(blend(T.RAISED, T.HOVER, h), T.PRESSED, pr)
            border, style = blend(T.BORDER_STRONG, T.ACCENT_TEXT, ring), Qt.SolidLine
        else:
            ground = blend(T.PANEL, T.RAISED, h)
            border, style = blend(T.BORDER_STRONG, T.ACCENT_TEXT, ring), Qt.DashLine
        pen = QPen(border, 1.5 if self._drag == "accept" else 1, style)
        if style == Qt.DashLine:
            pen.setDashPattern([4, 3])
        p.setPen(pen)
        p.setBrush(ground)
        p.drawRoundedRect(rect, T.RADIUS_LG, T.RADIUS_LG)
        if self.hasFocus():
            p.setPen(QPen(QColor(T.ACCENT_TEXT), 2))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(rect.adjusted(1, 1, -1, -1), T.RADIUS_LG - 1, T.RADIUS_LG - 1)

        if not enabled:
            p.setOpacity(0.5)

        # Icon tile.
        tile = QRectF(14, (self.height() - 44) / 2, 44, 44)
        active = filled or self._drag == "accept"
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(T.ACCENT_SOFT) if active else blend(T.HOVER, T.ACCENT_SOFT, h))
        p.drawRoundedRect(tile, 9, 9)
        icon_name = "drop" if self._drag == "accept" else self._icon_name
        p.drawPixmap(int(tile.center().x() - 11), int(tile.center().y() - 11),
                     icon_pixmap(icon_name, T.ACCENT_TEXT if (active or h > 0.5) else T.TEXT_2, 22))

        # Open-in-Explorer button.
        right = self.width() - 14
        open_rect = self._open_rect()
        if filled and not open_rect.isNull():
            if self._hover_open and enabled:
                p.setBrush(QColor(T.PRESSED))
                p.drawRoundedRect(open_rect, 7, 7)
            p.drawPixmap(int(open_rect.center().x() - 8), int(open_rect.center().y() - 8),
                         icon_pixmap("external", T.TEXT if self._hover_open else T.TEXT_2, 16))
            right = open_rect.left() - 8

        x = tile.right() + 14
        width = right - x
        caption_font = label_font(12, self.font())
        title_font = display_font(15, QFont.Bold, self.font())
        small_font = QFont(self.font())
        small_font.setPixelSize(12)
        top = (self.height() - 77) / 2 if (self._path and self._drag is None) else (self.height() - 58) / 2

        # Line 1: caption, e.g. INPUT FOLDER.
        p.setFont(caption_font)
        p.setPen(QColor(T.ACCENT_TEXT if self._drag == "accept" else T.TEXT_3))
        p.drawText(QRectF(x, top, width, 16), Qt.AlignLeft | Qt.AlignVCenter, self._caption.upper())

        # Line 2: the folder name, or what to do.
        if self._drag == "accept":
            title, sub = "Drop to use this folder", "Release to choose it"
        elif filled:
            title, sub = Path(self._path).name or self._path, self._path
        elif not enabled:
            title, sub = self._empty_title, self._disabled_hint
        else:
            title, sub = self._empty_title, self._empty_hint
        p.setFont(title_font)
        p.setPen(QColor(T.TEXT))
        p.drawText(QRectF(x, top + 18, width, 22), Qt.AlignLeft | Qt.AlignVCenter,
                   QFontMetrics(title_font).elidedText(title, Qt.ElideMiddle, int(width)))

        # Line 3: the full location (shortened in the middle so the drive and the end stay), or a hint.
        fm = QFontMetrics(small_font)
        p.setFont(small_font)
        p.setPen(QColor(T.TEXT_2 if filled and self._drag is None else T.TEXT_3))
        p.drawText(QRectF(x, top + 41, width, 17), Qt.AlignLeft | Qt.AlignVCenter,
                   fm.elidedText(sub, Qt.ElideMiddle if filled else Qt.ElideRight, int(width)))

        # Line 4: what is in the folder, with a green (fine) or amber (look at this) dot.
        meta_text, ok = self._meta
        if filled and self._drag is None and meta_text:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(T.SUCCESS if ok else T.WARNING))
            p.drawEllipse(QPointF(x + 3.5, top + 68.5), 3, 3)
            p.setPen(QColor(T.TEXT_2 if ok else T.WARNING))
            p.drawText(QRectF(x + 13, top + 60, width - 13, 17), Qt.AlignLeft | Qt.AlignVCenter,
                       fm.elidedText(meta_text, Qt.ElideRight, int(width - 13)))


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
OPTIONAL_STEPS = ("sky", "web", "tone")     # when one of these fails, the photo itself is still there
_OUT_BACK = QEasingCurve(QEasingCurve.OutBack)
_OUT_BACK.setOvershoot(2.2)
SCENE_ROLE = Qt.UserRole + 4
QUALITY_ROLE = Qt.UserRole + 3  # list-row data: (quality gate verdict, [reasons in plain words])
STEPS_ROLE = Qt.UserRole + 2    # list-row data: (statuses in PIPELINE_STEPS order, current-step text)

_STEP_COLOURS = {               # status -> (strip / icon colour, soft ground)
    "pending": (T.BORDER_STRONG, T.PANEL),
    "running": (T.ACCENT_TEXT, T.ACCENT_SOFT),
    "done": (T.SUCCESS, T.SUCCESS_SOFT),
    "skipped": (T.TEXT_OFF, T.RAISED),
    "failed": (T.DANGER, T.DANGER_SOFT),
    "waiting": (T.WARNING, T.WARNING_SOFT),
}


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


class PipelineView(QWidget):
    """A vertical timeline of the steps one bracket goes through, painted live.

    Show a record with set_record(); the view keeps repainting while a step runs so
    the spinner turns and the running time counts up. It only draws.
    """

    ROW = 56
    HEAD = 92

    def __init__(self, parent=None):
        super().__init__(parent)
        self._title = "No bracket selected"
        self._record = None
        self._live = False
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self._seen = (None, {})              # (record id, statuses last painted): to spot steps that just finished
        self._pops = {}                      # step id -> time its marker started to pop
        self._bar = Tween(self)              # the header progress line glides
        self.setMinimumHeight(self.HEAD + self.ROW * len(PIPELINE_STEPS) + 12)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

    def sizeHint(self):
        return QSize(280, self.minimumHeight())

    POP = 0.32                               # seconds a finished step's marker takes to pop in

    def set_record(self, title, record, live=False):
        now = time.perf_counter()
        same = record is not None and self._seen[0] == id(record)
        statuses = {sid: e["status"] for sid, e in record["steps"].items()} if record else {}
        if same and motion.motion_enabled():
            for sid, status in statuses.items():
                if status in ("done", "failed", "skipped") and self._seen[1].get(sid) != status:
                    self._pops[sid] = now
        else:
            self._pops = {}                  # another bracket: show it as it is, no pops
        self._seen = (id(record) if record is not None else None, statuses)
        self._title, self._record, self._live = title, record, live
        share = self._headline(now)[2]
        if same:
            self._bar.to(share, 420)
        else:
            self._bar.set(share)
        self._tick()

    def _busy(self):
        running = self._record is not None and any(e["status"] == "running"
                                                   for e in self._record["steps"].values())
        return running or bool(self._pops) or self._live

    def _tick(self):
        if self._busy():
            if not self._timer.isActive():
                self._timer.start()
        else:
            self._timer.stop()
        self.update()

    # --- text for the header ---
    def _headline(self, now):
        r = self._record
        if r is None:
            return "Not processed yet", T.TEXT_3, 0.0
        if r["t0"] is None:
            return "Queued: waits for its turn in this run", T.TEXT_3, 0.0
        steps = r["steps"]
        finished = sum(1 for e in steps.values() if e["status"] in ("done", "skipped", "failed"))
        share = finished / len(steps)
        elapsed = (r["t1"] or now) - r["t0"]
        failed = [m for sid, m, _n in PIPELINE_STEPS
                  if steps[sid]["status"] == "failed" and sid not in OPTIONAL_STEPS]
        problems = [m for sid, m, _n in PIPELINE_STEPS
                    if steps[sid]["status"] == "failed" and sid in OPTIONAL_STEPS]
        if r["ok"] is False or failed:
            where = f" at {failed[0]}" if failed else ""
            return f"Failed{where} · {elapsed:.1f} s", T.DANGER, share
        running = [n for n, (sid, _m, _x) in enumerate(PIPELINE_STEPS, 1) if steps[sid]["status"] == "running"]
        if running:
            return f"Working · step {running[0]} of {len(steps)} · {elapsed:.1f} s", T.ACCENT_TEXT, share
        if any(e["status"] == "waiting" for e in steps.values()):
            return f"Waiting for the rest of the shoot · {elapsed:.1f} s", T.WARNING, share
        if problems and r["t1"] is not None:
            return f"Done with problems ({', '.join(problems)}) · {elapsed:.1f} s", T.WARNING, 1.0
        if r["t1"] is not None or finished == len(steps):
            return f"Done in {elapsed:.1f} s", T.SUCCESS, 1.0
        return "Queued", T.TEXT_3, share

    def paintEvent(self, _event):
        now = time.perf_counter()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()

        # Header: bracket name, a LIVE tag when following the run, the state, a progress line.
        p.setFont(display_font(17, QFont.ExtraBold, self.font()))
        p.setPen(QColor(T.TEXT))
        p.drawText(QRectF(0, 0, w - 60, 24), Qt.AlignLeft | Qt.AlignVCenter, self._title)
        if self._live:
            tag_font = label_font(11, self.font())
            tag = QRectF(w - 50, 3, 50, 20)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(T.ACCENT_SOFT))
            p.drawRoundedRect(tag, 10, 10)
            pulse = 0.55 + 0.45 * abs(math.sin(now * 3))
            dot = QColor(T.ACCENT_TEXT)
            dot.setAlphaF(pulse)
            p.setBrush(dot)
            p.drawEllipse(QPointF(tag.left() + 10, tag.center().y()), 3, 3)
            p.setFont(tag_font)
            p.setPen(QColor(T.ACCENT_TEXT))
            p.drawText(tag.adjusted(16, 0, 0, 0), Qt.AlignLeft | Qt.AlignVCenter, "LIVE")

        text, colour, share = self._headline(now)
        small = QFont(self.font())
        small.setPixelSize(12)
        p.setFont(small)
        p.setPen(QColor(colour))
        p.drawText(QRectF(0, 28, w, 18), Qt.AlignLeft | Qt.AlignVCenter, text)
        bar = QRectF(0, 54, w, 4)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(T.RAISED))
        p.drawRoundedRect(bar, 2, 2)
        shown = self._bar.value
        if shown > 0.001:
            p.setBrush(QColor(colour if colour != T.TEXT_3 else T.ACCENT))
            p.drawRoundedRect(QRectF(0, 54, max(4.0, w * shown), 4), 2, 2)

        # Timeline.
        name_font = QFont(self.font())
        name_font.setPixelSize(13)
        tag_font = label_font(11, self.font())
        steps = self._record["steps"] if self._record else None
        cx = 13.0
        for n, (sid, module, name) in enumerate(PIPELINE_STEPS):
            top = self.HEAD - 16 + n * self.ROW
            entry = steps[sid] if steps else {"status": "pending", "note": "", "t0": None, "secs": None}
            status = entry["status"]
            fg, soft = _STEP_COLOURS[status]
            cy = top + 13

            # The step being worked on sits on a soft band, so the eye finds it at once.
            if status == "running":
                band = QColor(T.ACCENT_SOFT)
                band.setAlphaF(0.55 + 0.15 * math.sin(now * 2.4))
                p.setPen(Qt.NoPen)
                p.setBrush(band)
                p.drawRoundedRect(QRectF(cx + 18, top - 4, w - cx - 18 + 0.0, self.ROW - 10), 8, 8)

            # Connector to the next step: coloured once this step is behind us.
            if n < len(PIPELINE_STEPS) - 1:
                behind = status in ("done", "skipped")
                p.setPen(QPen(QColor(T.SUCCESS if status == "done" else T.BORDER_STRONG if not behind else T.TEXT_OFF),
                              2, Qt.SolidLine if behind else Qt.DotLine, Qt.RoundCap))
                p.drawLine(QPointF(cx, cy + 15), QPointF(cx, cy + self.ROW - 15))

            # A step that has just finished pops in: scale 0.6 -> 1.08 -> 1 (OutBack).
            pop = self._pops.get(sid)
            if pop is not None:
                t = (now - pop) / self.POP
                if t >= 1:
                    del self._pops[sid]
                    pop = None
            p.save()
            if pop is not None:
                scale = 0.6 + 0.4 * _OUT_BACK.valueForProgress(max(0.0, t))
                p.translate(cx, cy)
                p.scale(scale, scale)
                p.translate(-cx, -cy)
                if status == "done":                      # a ring that spreads and fades once
                    halo = QColor(T.SUCCESS)
                    halo.setAlphaF(0.45 * (1 - t))
                    p.setPen(QPen(halo, 2))
                    p.setBrush(Qt.NoBrush)
                    p.drawEllipse(QPointF(cx, cy), 11 + 7 * t, 11 + 7 * t)
            self._paint_marker(p, QPointF(cx, cy), status, fg, soft, now)
            p.restore()

            # Name and module tag.
            x = cx + 24
            name_font.setWeight(QFont.DemiBold if status == "running" else QFont.Medium)
            p.setFont(name_font)
            p.setPen(QColor(T.TEXT if status in ("running", "done", "failed", "waiting") else T.TEXT_3))
            tag_w = QFontMetrics(tag_font).horizontalAdvance(module) + 14
            name_w = w - x - tag_w - 8
            p.drawText(QRectF(x, top + 2, name_w, 22), Qt.AlignLeft | Qt.AlignVCenter,
                       QFontMetrics(name_font).elidedText(name, Qt.ElideRight, int(name_w)))
            tag = QRectF(w - tag_w, top + 5, tag_w, 16)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(soft if status != "pending" else T.RAISED))
            p.drawRoundedRect(tag, 8, 8)
            p.setFont(tag_font)
            p.setPen(QColor(fg if status != "pending" else T.TEXT_3))
            p.drawText(tag, Qt.AlignCenter, module)

            # Note and time.
            if status == "running" and entry["t0"] is not None:
                secs = f"{now - entry['t0']:.1f} s"
            elif entry["secs"] is not None:
                secs = f"{entry['secs']:.1f} s"
            else:
                secs = ""
            note = entry["note"] or {"pending": "Not started", "running": "Working…",
                                     "skipped": "Skipped", "waiting": "Waiting"}.get(status, "")
            p.setFont(small)
            fm = QFontMetrics(small)
            secs_w = fm.horizontalAdvance(secs) + 8 if secs else 0
            if secs:
                p.setPen(QColor(T.TEXT_2 if status == "running" else T.TEXT_3))
                p.drawText(QRectF(w - secs_w, top + 24, secs_w, 18), Qt.AlignRight | Qt.AlignVCenter, secs)
            p.setPen(QColor({"running": T.ACCENT_TEXT, "failed": T.DANGER, "waiting": T.WARNING,
                             "done": T.TEXT_2}.get(status, T.TEXT_3)))
            p.drawText(QRectF(x, top + 24, w - x - secs_w, 18), Qt.AlignLeft | Qt.AlignVCenter,
                       fm.elidedText(note, Qt.ElideRight, int(w - x - secs_w)))

    @staticmethod
    def _paint_marker(p, c, status, fg, soft, now):
        r = 11.0
        p.setBrush(QColor(soft))
        if status == "pending":
            p.setPen(QPen(QColor(T.BORDER_STRONG), 1.5))
            p.drawEllipse(c, r, r)
            return
        if status == "running":
            p.setPen(Qt.NoPen)
            p.drawEllipse(c, r, r)
            p.setPen(QPen(QColor(fg), 2.2, Qt.SolidLine, Qt.RoundCap))
            p.setBrush(Qt.NoBrush)
            start = int(-(now * 360 % 360) * 16)               # one turn a second
            p.drawArc(QRectF(c.x() - r + 2, c.y() - r + 2, 2 * r - 4, 2 * r - 4), start, 100 * 16)
            return
        p.setPen(Qt.NoPen)
        p.drawEllipse(c, r, r)
        pen = QPen(QColor(fg), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        x, y = c.x(), c.y()
        if status == "done":
            path = QPainterPath(QPointF(x - 4.5, y + 0.5))
            path.lineTo(x - 1.2, y + 3.8)
            path.lineTo(x + 4.8, y - 3.2)
            p.drawPath(path)
        elif status == "failed":
            p.drawLine(QPointF(x - 3.8, y - 3.8), QPointF(x + 3.8, y + 3.8))
            p.drawLine(QPointF(x + 3.8, y - 3.8), QPointF(x - 3.8, y + 3.8))
        elif status == "skipped":
            p.drawLine(QPointF(x - 4, y), QPointF(x + 4, y))
        elif status == "waiting":
            p.drawLine(QPointF(x, y - 4.5), QPointF(x, y))
            p.drawLine(QPointF(x, y), QPointF(x + 3.5, y + 2.5))


# --- the photo of the bracket being processed -----------------------------------

class BracketPreviewCard(QWidget):
    """A picture of the bracket the pipeline view is showing, so you can see which photo is
    being worked on. It only draws: MainWindow loads the picture and calls set_bracket().

    While the run follows a bracket the card wears a gold "NOW PROCESSING" chip with a
    pulsing dot; for any other bracket it says "SELECTED BRACKET". A new picture
    cross-fades in and settles from 103 % to 100 %.
    """

    HEIGHT = 188

    def __init__(self, parent=None):
        super().__init__(parent)
        self._title = self._file = ""
        self._image = None              # QImage of the middle exposure, or None
        self._state = "empty"           # "empty", "loading", "ready" or "failed"
        self._live = False
        self._scaled = None             # (size, QPixmap) cache of the cover-fitted picture
        self._old = None                # the previous picture, fading out
        self._fade = Tween(self, 1.0)
        self._timer = QTimer(self)      # pulse and loading shimmer
        self._timer.setInterval(33)
        self._timer.timeout.connect(self.update)
        self.setFixedHeight(self.HEIGHT)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setVisible(False)

    def sizeHint(self):
        return QSize(280, self.HEIGHT)

    def state(self):
        return self._state

    def set_bracket(self, title, file_name, image=None, state="ready", live=False):
        """Show one bracket. `image` is a QImage (state "ready"), or None while it loads or if it failed."""
        if image is not self._image:
            self._old = self._scaled[1] if (self._scaled and self._fade.value > 0.5) else None
            self._image, self._scaled = image, None
            if image is not None:
                self._fade.set(0.0)
                self._fade.to(1.0, motion.IMAGE)
        self._title, self._file, self._state, self._live = title, file_name, state, live
        self.setToolTip(file_name)
        self.setAccessibleName(f"{title}: {file_name}")
        self.setVisible(True)
        busy = motion.motion_enabled() and (live or state == "loading")
        if busy and not self._timer.isActive():
            self._timer.start()
        elif not busy:
            self._timer.stop()
        self.update()

    def clear(self):
        self._image = self._scaled = self._old = None
        self._state, self._live = "empty", False
        self._timer.stop()
        self.setVisible(False)

    def _cover(self, size):
        """The picture scaled to fill `size` (cropping the overflow), cached per size."""
        if self._image is None:
            return None
        if self._scaled is None or self._scaled[0] != size:
            ratio = self.devicePixelRatioF()
            pix = QPixmap.fromImage(self._image).scaled(size * ratio, Qt.KeepAspectRatioByExpanding,
                                                        Qt.SmoothTransformation)
            pix.setDevicePixelRatio(ratio)
            self._scaled = (size, pix)
        return self._scaled[1]

    def _draw_cover(self, p, pix, rect, scale):
        ratio = pix.devicePixelRatio() or 1.0
        w, h = pix.width() / ratio * scale, pix.height() / ratio * scale
        p.drawPixmap(QRectF(rect.center().x() - w / 2, rect.center().y() - h / 2, w, h), pix,
                     QRectF(pix.rect()))

    def paintEvent(self, _event):
        now = time.perf_counter()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        shape = QPainterPath()
        shape.addRoundedRect(rect, T.RADIUS_LG, T.RADIUS_LG)
        p.save()
        p.setClipPath(shape)
        p.fillRect(rect, QColor(T.CANVAS))

        if self._state == "loading":
            # A soft band sweeping across while the picture loads.
            x = (now * 0.9 % 1.6 - 0.3) * rect.width()
            grad = QLinearGradient(QPointF(x - 120, 0), QPointF(x + 120, 0))
            grad.setColorAt(0, QColor(T.PANEL))
            grad.setColorAt(0.5, QColor(T.RAISED))
            grad.setColorAt(1, QColor(T.PANEL))
            p.fillRect(rect, grad)
        elif self._state == "failed" or (self._state == "ready" and self._image is None):
            p.drawPixmap(int(rect.center().x() - 16), int(rect.center().y() - 34), icon_pixmap("image", T.TEXT_OFF, 32))

        t = self._fade.value
        if self._old is not None and t < 1.0:
            p.setOpacity(1.0 - t)
            self._draw_cover(p, self._old, rect, 1.0)
        pix = self._cover(self.size())
        if pix is not None:
            p.setOpacity(t)
            self._draw_cover(p, pix, rect, 1.03 - 0.03 * t)
        if t >= 1.0:
            self._old = None
        p.setOpacity(1.0)

        # Darken the lower part so the text reads on any photo.
        shade = QLinearGradient(QPointF(0, rect.top() + rect.height() * 0.35), QPointF(0, rect.bottom()))
        clear, dark = QColor(T.APP), QColor(T.APP)
        clear.setAlphaF(0.0)
        dark.setAlphaF(0.92)
        shade.setColorAt(0, clear)
        shade.setColorAt(1, dark)
        p.fillRect(rect, shade)

        # Chip, top left.
        chip_font = label_font(11, self.font())
        p.setFont(chip_font)
        label = "NOW PROCESSING" if self._live else "SELECTED BRACKET"
        chip_w = QFontMetrics(chip_font).horizontalAdvance(label) + (34 if self._live else 22)
        chip = QRectF(rect.left() + 12, rect.top() + 12, chip_w, 24)
        p.setPen(Qt.NoPen)
        if self._live:
            p.setBrush(QColor(T.ACCENT))
            p.drawRoundedRect(chip, 12, 12)
            pulse = 0.45 + 0.55 * abs(math.sin(now * 3)) if motion.motion_enabled() else 1.0
            ring = QColor(T.ACCENT_INK)
            ring.setAlphaF(0.25 * pulse)
            p.setBrush(ring)
            p.drawEllipse(QPointF(chip.left() + 14, chip.center().y()), 6, 6)
            p.setBrush(QColor(T.ACCENT_INK))
            p.drawEllipse(QPointF(chip.left() + 14, chip.center().y()), 3, 3)
            p.setPen(QColor(T.ACCENT_INK))
            p.drawText(chip.adjusted(24, 0, 0, 0), Qt.AlignLeft | Qt.AlignVCenter, label)
        else:
            back = QColor(T.APP)
            back.setAlphaF(0.78)
            p.setBrush(back)
            p.drawRoundedRect(chip, 12, 12)
            p.setPen(QColor(T.TEXT))
            p.drawText(chip, Qt.AlignCenter, label)

        # Title and file name, bottom left.
        inner_w = rect.width() - 28
        p.setFont(display_font(16, QFont.ExtraBold, self.font()))
        p.setPen(QColor(T.TEXT))
        p.drawText(QRectF(rect.left() + 14, rect.bottom() - 52, inner_w, 22), Qt.AlignLeft | Qt.AlignVCenter,
                   self._title)
        small = QFont(self.font())
        small.setPixelSize(12)
        p.setFont(small)
        p.setPen(QColor(T.TEXT_2))
        detail = {"loading": f"{self._file} · loading preview…",
                  "failed": f"{self._file} · no preview available"}.get(self._state, self._file)
        p.drawText(QRectF(rect.left() + 14, rect.bottom() - 30, inner_w, 18), Qt.AlignLeft | Qt.AlignVCenter,
                   QFontMetrics(small).elidedText(detail, Qt.ElideMiddle, int(inner_w)))
        p.restore()

        p.setPen(QPen(QColor(T.BORDER_STRONG), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(rect, T.RADIUS_LG, T.RADIUS_LG)
