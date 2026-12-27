"""
ui/motion.py — small animation helpers for the EstateLens window.

Display only: nothing here touches processing. Timings and curves follow the reference
site (governex.vercel.app): one long, soft ease-out, cubic-bezier(.16, 1, .3, 1), at
160 / 280 / 420 ms; hover in 280 ms, hover out 200 ms, press 100 ms, a sliding indicator
280 ms, an image 420 ms. When Windows' "Animation
effects" setting is off (Settings > Accessibility > Visual effects), every duration
becomes 0 and things jump to their end state.
"""

import os
import sys

from PySide6.QtCore import (
    QEasingCurve, QEvent, QObject, QPoint, QPointF, QPropertyAnimation, Qt, QTimer, QVariantAnimation,
)
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import QGraphicsOpacityEffect, QLabel, QWidget

from ui.style import pt

HOVER_IN, HOVER_OUT, PRESS, SLIDE, PANEL, IMAGE = 280, 200, 100, 280, 280, 420

_motion = None


def motion_enabled():
    """False when the user asked Windows for fewer animations (or ESTATELENS_REDUCED_MOTION=1)."""
    global _motion
    if _motion is None:
        _motion = os.environ.get("ESTATELENS_REDUCED_MOTION") != "1"
        if _motion and sys.platform == "win32":
            try:
                import ctypes
                enabled = ctypes.c_int(1)
                SPI_GETCLIENTAREAANIMATION = 0x1042
                if ctypes.windll.user32.SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0,
                                                              ctypes.byref(enabled), 0):
                    _motion = bool(enabled.value)
            except Exception:
                pass
    return _motion


def duration(ms):
    return ms if motion_enabled() else 0


def _bezier(x1, y1, x2, y2):
    curve = QEasingCurve(QEasingCurve.BezierSpline)
    curve.addCubicBezierSegment(QPointF(x1, y1), QPointF(x2, y2), QPointF(1, 1))
    return curve


EASE = _bezier(0.16, 1, 0.3, 1)         # every UI step (the reference's --ease-out)
EASE_IO = _bezier(0.65, 0, 0.35, 1)     # something travelling (the tab pill); --ease-in-out


def blend(a, b, t):
    """Colour a..b at t in 0..1 (accepts hex strings or QColor)."""
    a, b = QColor(a), QColor(b)
    t = max(0.0, min(1.0, t))
    return QColor(round(a.red() + (b.red() - a.red()) * t), round(a.green() + (b.green() - a.green()) * t),
                  round(a.blue() + (b.blue() - a.blue()) * t), round(a.alpha() + (b.alpha() - a.alpha()) * t))


class Tween(QObject):
    """One animated number, 0..1 by default, that repaints `widget` as it moves.

    tween.to(1.0, 150) starts from wherever the value is now, so a hover that ends
    half way reverses smoothly instead of jumping.
    """

    def __init__(self, widget, value=0.0, curve=None):
        super().__init__(widget)
        self.value = float(value)
        self._widget = widget
        self._anim = QVariantAnimation(self)
        self._anim.setEasingCurve(curve or EASE)
        self._anim.valueChanged.connect(self._step)

    def _step(self, v):
        self.value = float(v)
        self._widget.update()

    def to(self, target, ms):
        self._anim.stop()
        ms = duration(ms)
        if ms <= 0 or abs(self.value - target) < 1e-3:
            self._step(target)
            return
        self._anim.setStartValue(self.value)
        self._anim.setEndValue(float(target))
        self._anim.setDuration(ms)
        self._anim.start()

    def set(self, value):
        """Jump straight to `value`, no animation (for a widget nobody can see yet)."""
        self._anim.stop()
        self._step(value)

    def running(self):
        return self._anim.state() == QVariantAnimation.Running


def fade_in(widget, ms=PANEL):
    """Fade a widget in from transparent; the effect is removed again at the end."""
    ms = duration(ms)
    if ms <= 0:
        return
    effect = QGraphicsOpacityEffect(widget)
    effect.setOpacity(0.0)
    widget.setGraphicsEffect(effect)
    anim = QPropertyAnimation(effect, b"opacity", widget)
    anim.setDuration(ms)
    anim.setStartValue(0.0)
    anim.setEndValue(1.0)
    anim.setEasingCurve(EASE)
    anim.finished.connect(lambda: widget.setGraphicsEffect(None))
    anim.start(QPropertyAnimation.DeleteWhenStopped)


def fade_window_in(window, ms=220):
    ms = duration(ms)
    if ms <= 0:
        return
    window.setWindowOpacity(0.0)
    anim = QPropertyAnimation(window, b"windowOpacity", window)
    anim.setDuration(ms)
    anim.setStartValue(0.0)
    anim.setEndValue(1.0)
    anim.setEasingCurve(EASE)
    anim.start(QPropertyAnimation.DeleteWhenStopped)


class Toast(QWidget):
    """A short notice that slides down at the top centre of the photo area, then leaves on its own.

    show_message("5 brackets processed in 66 s", "success"). It never takes focus or blocks clicks
    for long: it is gone after `hold_ms`, and clicking it dismisses it at once.
    """

    TOP, SIDE, WIDEST = 16, 12, 540           # px: below the area's top, beside it, and its largest width

    def __init__(self, parent, tokens, area, follow):
        """`area`: a function that returns the QRect of `parent` to stay in. `follow`: when this widget changes
        its size, so does the area."""
        super().__init__(parent)
        self.T = tokens
        self._area = area
        follow.installEventFilter(self)
        self.setAttribute(Qt.WA_StyledBackground, False)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setCursor(Qt.PointingHandCursor)
        self._text, self._kind = "", "success"
        self._label = QLabel(self)            # for accessibility tools: the notice as text
        self._label.hide()
        self._opacity = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self._opacity)
        self._slide = QVariantAnimation(self)
        self._slide.setEasingCurve(EASE)
        self._slide.valueChanged.connect(self._place)
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.dismiss)
        self._t = 0.0
        self.hide()

    def show_message(self, text, kind="success", hold_ms=4200):
        self._text, self._kind = text, kind
        self._label.setText(text)
        self.setAccessibleName(text)
        font = QFont(self.font())
        font.setPointSizeF(pt(14.5))
        font.setWeight(QFont.DemiBold)
        self.setFont(font)
        self._fit()
        self.show()
        self.raise_()
        self._animate(1.0, 260)
        self._hide_timer.start(hold_ms)

    def _fit(self):
        """As wide as its text, up to the area's width; a longer text wraps and the box grows downwards."""
        width = min(self.fontMetrics().horizontalAdvance(self._text) + 64, self.WIDEST,
                    max(200, self._area().width() - 2 * self.SIDE))
        text_height = self.fontMetrics().boundingRect(0, 0, width - 53, 1000, Qt.TextWordWrap, self._text).height()
        self.resize(width, max(44, text_height + 22))

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Resize, QEvent.Move) and self.isVisible():
            self._fit()
            self._place(self._t)
        return super().eventFilter(watched, event)

    def dismiss(self):
        self._hide_timer.stop()
        self._animate(0.0, 180)

    def mousePressEvent(self, _event):
        self.dismiss()

    def _animate(self, target, ms):
        self._slide.stop()
        ms = duration(ms)
        if ms <= 0:
            self._place(target)
            return
        self._slide.setStartValue(self._t)
        self._slide.setEndValue(target)
        self._slide.setDuration(ms)
        self._slide.start()
        if target:
            self.show()                       # the first step is at 0, where _place hides it

    def _place(self, t):
        self._t = float(t)
        area = self._area()
        x = area.x() + (area.width() - self.width()) // 2
        self.move(QPoint(x, area.y() + self.TOP - round((1 - self._t) * 16)))
        self._opacity.setOpacity(self._t)
        if self._t <= 0.001:
            self.hide()

    def paintEvent(self, _event):
        T = self.T
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        colour = {"success": T.SUCCESS, "warning": T.WARNING, "danger": T.DANGER}.get(self._kind, T.ACCENT_TEXT)
        r = self.rect().adjusted(0, 0, -1, -1)
        p.setPen(QColor(T.BORDER_STRONG))
        p.setBrush(QColor(T.RAISED))
        p.drawRoundedRect(r, T.RADIUS, T.RADIUS)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(colour))
        p.drawEllipse(QPointF(24, r.center().y() + 0.5), 4, 4)
        p.setPen(QColor(T.TEXT))
        p.drawText(r.adjusted(38, 0, -14, 0), Qt.AlignVCenter | Qt.AlignLeft | Qt.TextWordWrap, self._text)
