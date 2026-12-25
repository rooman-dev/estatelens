"""Cursor-anchored zoom shared by one or more preview widgets."""

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor

from ui.style import pt

MAX_SCALE = 2.0


class Zoom(QObject):
    requested = Signal()
    changed = Signal()          # the size on screen or the photos: a readout elsewhere may be out of date

    def __init__(self, *views):
        super().__init__(views[0])
        self.views = views
        self.pan = True             # dragging moves a zoomed photo
        self.corner = True          # show the percentage in the corner of each view
        self.sizes = ()
        for view in views:
            view.installEventFilter(self)
        self.reset()

    def reset(self, sizes=()):
        self.sizes = sizes
        self._factor = 1.0
        self.offset = QPointF()
        self.drag = None
        self.full = None
        self.token = object()
        self.loading = False
        for view in self.views:
            view.update()
        self.changed.emit()

    def fit_scale(self, view):
        """Physical screen pixels per native image pixel at fit."""
        width = self.sizes[self.views.index(view)][0]
        return view.frame().width() * view.devicePixelRatioF() / width

    def limit_fit(self, view, frame):
        """Even a tiny image in a large window must stay at or below 200%."""
        if self.sizes:
            maximum = MAX_SCALE * self.sizes[self.views.index(view)][0] / view.devicePixelRatioF()
            if frame.width() > maximum:
                centre = frame.center()
                frame.setSize(frame.size() * (maximum / frame.width()))
                frame.moveCenter(centre)
        return frame

    def max_factor(self):
        # Cropping or half-size output can make the two native resolutions different.
        scale = max(self.fit_scale(view) for view in self.views)
        return max(1., MAX_SCALE / scale) if scale else 1.

    @property
    def factor(self):
        # Re-evaluate after resizing the panes or moving to a higher-DPI display.
        return min(self._factor, self.max_factor()) if self.sizes else 1.

    def percent(self, view):
        return round(100 * self.factor * self.fit_scale(view))

    def paint_percent(self, painter, view):
        if not self.sizes or not self.corner:
            return
        painter.save()
        painter.setOpacity(1)
        font = view.font()
        font.setPointSizeF(pt(13.5))
        font.setBold(True)
        painter.setFont(font)
        box = QRectF(view.width() - 68, view.height() - 34, 58, 24)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(0, 0, 0, 205))
        painter.drawRoundedRect(box, 2, 2)
        painter.setPen(Qt.white)
        painter.drawText(box, Qt.AlignCenter, f"{self.percent(view)}%")
        painter.restore()

    def bounded_offset(self):
        bound = max(0., (self.factor - 1) / 2)
        return QPointF(*(min(bound, max(-bound, v)) for v in (self.offset.x(), self.offset.y())))

    def target(self, frame):
        size = frame.size() * self.factor
        offset = self.bounded_offset()
        centre = frame.center() + QPointF(offset.x() * frame.width(), offset.y() * frame.height())
        return QRectF(centre.x() - size.width()/2, centre.y() - size.height()/2, size.width(), size.height())

    def zoom_to(self, view, factor, pos=None):
        """Zoom to `factor` times the fitted size, keeping the point under `pos` (or the middle) in place."""
        frame = view.frame()
        if not self.sizes or frame.isEmpty():
            return
        factor = min(max(1., factor), self.max_factor())
        if factor == 1:
            self.reset(self.sizes)
            return
        delta = (pos if pos is not None else frame.center()) - frame.center()
        anchor = QPointF(delta.x() / frame.width(), delta.y() / frame.height())
        self.offset = anchor + (self.offset - anchor) * (factor / self.factor)
        self._factor = factor
        self.offset = self.bounded_offset()
        if self.full is None and not self.loading:
            self.requested.emit()
        for widget in self.views:
            widget.update()
        self.changed.emit()

    def eventFilter(self, view, event):
        kind = event.type()
        if not self.sizes or kind not in (QEvent.Wheel, QEvent.MouseButtonDblClick,
                                           QEvent.MouseButtonPress, QEvent.MouseButtonRelease, QEvent.MouseMove):
            return False
        frame = view.frame()
        if frame.isEmpty():
            return False
        pos = event.position()
        if kind in (QEvent.Wheel, QEvent.MouseButtonDblClick):
            if kind == QEvent.Wheel:
                factor = max(1., self.factor * 1.25 ** (event.angleDelta().y() / 120))
            else:
                factor = 1 / self.fit_scale(view) if self.factor == 1 else 1.
            self.zoom_to(view, factor, pos)
            return True
        elif kind == QEvent.MouseButtonPress and event.button() == Qt.LeftButton and self.factor > 1 and self.pan \
                and not getattr(view, "takes_drag", lambda _pos: False)(pos):
            self.drag = pos
            return True
        elif kind == QEvent.MouseMove and self.drag is not None and event.buttons() & Qt.LeftButton:
            delta = pos - self.drag
            self.drag = pos
            self.offset += QPointF(delta.x() / frame.width(), delta.y() / frame.height())
        else:
            if kind == QEvent.MouseButtonRelease:
                self.drag = None
            return False
        self.offset = self.bounded_offset()
        for widget in self.views:
            widget.update()
        return True
