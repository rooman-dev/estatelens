"""Cursor-anchored zoom shared by one or more preview widgets."""

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, Signal


class Zoom(QObject):
    requested = Signal()

    def __init__(self, *views):
        super().__init__(views[0])
        self.views = views
        self.sizes = ()
        for view in views:
            view.installEventFilter(self)
        self.reset()

    def reset(self, sizes=()):
        self.sizes = sizes
        self.factor = 1.0
        self.offset = QPointF()
        self.drag = None
        self.full = None
        self.token = object()
        self.loading = False
        for view in self.views:
            view.update()

    def target(self, frame):
        size = frame.size() * self.factor
        centre = frame.center() + QPointF(self.offset.x() * frame.width(), self.offset.y() * frame.height())
        return QRectF(centre.x() - size.width()/2, centre.y() - size.height()/2, size.width(), size.height())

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
                factor = max(1., min(64., self.factor * 1.25 ** (event.angleDelta().y() / 120)))
            else:
                width = self.sizes[self.views.index(view)][0]
                factor = width / (frame.width() * view.devicePixelRatioF()) if self.factor == 1 else 1.
            if factor == 1:
                self.reset(self.sizes)
                return True
            delta = pos - frame.center()
            anchor = QPointF(delta.x() / frame.width(), delta.y() / frame.height())
            self.offset = anchor + (self.offset - anchor) * (factor / self.factor)
            self.factor = factor
            if factor > 1 and self.full is None and not self.loading:
                self.requested.emit()
        elif kind == QEvent.MouseButtonPress and event.button() == Qt.LeftButton and self.factor > 1:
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
        bound = max(0., (self.factor - 1) / 2)
        self.offset = QPointF(*(min(bound, max(-bound, v)) for v in (self.offset.x(), self.offset.y())))
        for widget in self.views:
            widget.update()
        return True
