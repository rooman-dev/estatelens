"""The photo area in the middle of the window: one or two panes, and how they sit beside each other.

Only draws. MainWindow decides which pictures a step shows; Viewer decides where they go.
"""

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy, QWidget

from ui import motion
from ui.motion import Tween
from ui.style import T, sized
from ui.widgets import draw_icon

GAP = 14                    # between two photos, and around them


class Caption:
    """The label in a photo's corner. Its text is painted by the pane."""

    def __init__(self, pane):
        self._pane, self._text = pane, ""

    def text(self):
        return self._text

    def setText(self, text):
        self._text = text
        self._pane.setAccessibleDescription(text)
        self._pane.update()


def paint_caption(p, frame, text, base, right=False):
    """A dark label in the lower corner of a photo. Too narrow: only what stands before " · "."""
    font = sized(base, T.FONT_PX, QFont.Medium)
    edge, inside = (10, 11) if frame.width() > 110 else (5, 7)
    metrics, room = QFontMetrics(font), int(frame.width() - 2 * (edge + inside))
    if metrics.horizontalAdvance(text) > room:
        text = metrics.elidedText(text.split(" · ")[0], Qt.ElideRight, max(10, room))
    if not text:
        return
    width = metrics.horizontalAdvance(text) + 2 * inside
    box = QRectF(frame.right() - edge - width if right else frame.left() + edge, frame.bottom() - 28 - edge, width, 28)
    p.save()
    p.setOpacity(1)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(11, 12, 16, 217))
    p.drawRoundedRect(box, T.RADIUS, T.RADIUS)
    p.setFont(font)
    p.setPen(QColor(T.ACCENT))
    p.drawText(box, Qt.AlignCenter, text)
    p.restore()


class ImagePane(QLabel):
    """Shows a QImage scaled to fit whatever size the layout gives it.

    Size policy is Ignored on purpose: a QLabel sized to its own pixmap grows the
    layout, which resizes the label, which rescales the pixmap, so previews creep
    larger on every resize. Ignored breaks that loop.
    """

    changed = Signal()              # another picture, other exposures, or none

    def __init__(self, placeholder):
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignCenter)
        self.setWordWrap(True)
        self.setMinimumSize(60, 60)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMouseTracking(True)
        self.caption = Caption(self)
        self.align = Qt.AlignHCenter        # where a photo narrower than the pane goes
        self.margins = (GAP, GAP, GAP, GAP)
        self.columns = None                 # exposures: how many beside each other; None finds the largest
        self.under = None                   # slide view: the pane whose photo is left of the divider
        self.frames = []
        self.zoom = None
        self.setToolTip("Wheel to zoom, drag to pan, double-click for 100% or fit")
        self._placeholder = placeholder
        self._image = None
        self._scaled = None       # the photo scaled to the pane, painted by paintEvent
        self._old = None          # the photo it replaces, faded out underneath
        self._fade = Tween(self, 1.0)
        self._split = Tween(self, 0.5)
        self._dragging = False

    def set_image(self, image):
        self.frames = []
        # Look only: the new photo cross-fades over the old one in 350 ms.
        self._old = self._scaled if self._fade.value > 0.5 else self._old
        self._image = image
        self.setText("")
        self._redraw()
        self._fade.set(0.0)
        self._fade.to(1.0, motion.IMAGE)
        self.changed.emit()

    def area(self):
        left, top, right, bottom = self.margins
        return QRectF(self.rect()).adjusted(left, top, -right, -bottom)

    def _top(self, area, height):
        """Where something this high starts: against the other pane if that is above or below, else in the middle."""
        return (area.top() if self.align == Qt.AlignTop else area.bottom() - height if self.align == Qt.AlignBottom
                else area.center().y() - height / 2)

    def frame(self):
        if self._image is None:
            return QRectF()
        area = self.area()
        size = self._image.size().toSizeF().scaled(area.size(), Qt.KeepAspectRatio)
        x = (area.left() if self.align == Qt.AlignLeft else area.right() - size.width() if self.align == Qt.AlignRight
             else area.center().x() - size.width() / 2)
        frame = QRectF(x, self._top(area, size.height()), size.width(), size.height())
        return self.zoom.limit_fit(self, frame) if self.zoom else frame

    def shape(self):
        """Width for its height of what the pane shows, or None."""
        pictures = [self._image] if self._image is not None else [image for image, _label in self.frames]
        return next((image.width() / image.height() for image in pictures if image is not None), None)

    def picture(self):
        """The picture the histogram is about: the photo, or the brightest exposure."""
        return self._image if self._image is not None else next(
            (image for image, _label in reversed(self.frames) if image is not None), None)

    def set_frames(self, frames):
        self._drop_image()
        self.frames = frames
        self.setText("")
        self.changed.emit()

    def set_message(self, text):
        """No picture, and why."""
        self._drop_image()
        self.setText(text)
        self.changed.emit()

    def _drop_image(self):
        self.frames = []
        self._image = self._scaled = self._old = None
        self._fade.set(1.0)

    def clear_image(self):
        self.set_message(self._placeholder)

    def frame_cells(self):
        """Where each exposure goes, as large as they fit, together in the middle."""
        shape, count, area = self.shape() or 1.5, len(self.frames), self.area()
        best = (0, 1, 1)
        for columns in ((self.columns,) if self.columns else range(1, count + 1)):
            rows = (count + columns - 1) // columns
            width = min((area.width() - GAP * (columns - 1)) / columns, (area.height() - GAP * (rows - 1)) / rows * shape)
            best = max(best, (width, columns, rows))
        width, columns, rows = best
        height = width / shape
        x = area.center().x() - (columns * width + (columns - 1) * GAP) / 2
        if self.align == Qt.AlignRight:
            x = area.right() - columns * width
        y = self._top(area, rows * height + (rows - 1) * GAP)
        return [QRectF(x + n % columns * (width + GAP), y + n // columns * (height + GAP), width, height)
                for n in range(count)]

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._old = None          # sized for the old pane: drop it rather than draw it wrong
        self._redraw()

    # --- the divider of the slide view ---
    def split_x(self):
        frame = self.frame()
        return frame.left() + frame.width() * self._split.value

    def slide_to(self, x):
        frame = self.frame()
        if frame.width() > 0:
            self._split.set(max(0.0, min(1.0, (x - frame.left()) / frame.width())))

    def takes_drag(self, pos):
        """True if pressing here moves the divider, not a zoomed photo (asked by Zoom)."""
        return self.under is not None and (abs(pos.x() - self.split_x()) < 22 or not (self.zoom and self.zoom.pan))

    def mousePressEvent(self, event):
        if self.under is not None and event.button() == Qt.LeftButton:
            self._dragging = True
            self.setFocus(Qt.MouseFocusReason)
            self.slide_to(event.position().x())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._dragging:
            self.slide_to(event.position().x())
        elif self.under is not None:
            self.setCursor(Qt.SizeHorCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._dragging = False
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        where = {Qt.Key_Left: self._split.value - 0.02, Qt.Key_Right: self._split.value + 0.02,
                 Qt.Key_Home: 0.0, Qt.Key_End: 1.0}.get(event.key())
        if self.under is None or where is None:
            super().keyPressEvent(event)
            return
        self._split.to(max(0.0, min(1.0, where)), motion.HOVER_OUT)

    # --- painting ---
    def paintEvent(self, event):
        super().paintEvent(event)  # a message, if there is no picture
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        if self.frames:
            for (image, label), cell in zip(self.frames, self.frame_cells()):
                if image is not None:
                    target = QRectF(image.rect())
                    target.setSize(target.size().scaled(cell.size(), Qt.KeepAspectRatio))
                    target.moveCenter(cell.center())
                    painter.drawImage(target, image)
                else:
                    painter.fillRect(cell, QColor(T.PANEL))
                    painter.setPen(QColor(T.TEXT_2))
                    painter.drawText(cell, Qt.AlignCenter | Qt.TextWordWrap, "Preview unavailable")
                paint_caption(painter, cell, label, self.font())
            return
        if self._image is None:   # empty state: a picture icon above the placeholder text
            centre = self.rect().center()
            draw_icon(painter, centre.x() - 16, centre.y() - 56, "image", T.TRACK, 32)
            return
        frame, zoomed = self.frame(), bool(self.zoom and self.zoom.factor != 1)
        under = self.under._image if self.under is not None else None
        if zoomed:
            painter.setClipRect(self.area())
        t = self._fade.value
        if zoomed:
            image = self.zoom.full[self.zoom.views.index(self)] if self.zoom.full else self._image
            painter.drawImage(self.zoom.target(frame), image)
        else:
            if self._old is not None and t < 1.0:
                painter.setOpacity(1.0 - t)
                painter.drawPixmap(frame, self._old, QRectF(self._old.rect()))
            if self._scaled is not None:
                painter.setOpacity(t)
                painter.drawPixmap(frame, self._scaled, QRectF(self._scaled.rect()))
            painter.setOpacity(1.0)
            if t >= 1.0:
                self._old = None
        if under is not None:
            self._paint_under(painter, frame, zoomed, under)
        view = frame.intersected(self.area())
        paint_caption(painter, view, self.caption.text(), self.font(), right=under is not None)
        if self.zoom:
            self.zoom.paint_percent(painter, self)

    def _paint_under(self, p, frame, zoomed, image):
        """The other photo left of the divider, shown whole in the same frame."""
        x = self.split_x()
        target = self.zoom.target(frame) if zoomed else frame
        if zoomed and self.zoom.full:
            image = self.zoom.full[self.zoom.views.index(self.under)]
        size = QRectF(image.rect()).size().scaled(target.size(), Qt.KeepAspectRatio)
        place = QRectF(QPointF(), size)
        place.moveCenter(target.center())
        left = QRectF(frame.left(), frame.top(), x - frame.left(), frame.height()).intersected(self.area())
        p.save()
        p.setClipRect(left)
        p.fillRect(left, QColor(T.CANVAS))
        p.drawImage(place, image)
        paint_caption(p, frame, self.under.caption.text(), self.font())
        p.restore()
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(T.ACCENT), 2))
        p.drawLine(QPointF(x, frame.top()), QPointF(x, frame.bottom()))
        handle = QRectF(x - 18, frame.center().y() - 18, 36, 36)
        p.setPen(QPen(QColor(T.CANVAS), 2) if self.hasFocus() else Qt.NoPen)
        p.setBrush(QColor(T.ACCENT))
        p.drawRoundedRect(handle, T.RADIUS, T.RADIUS)
        p.setPen(QPen(QColor(T.ACCENT_INK), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.setBrush(Qt.NoBrush)
        for side in (-1, 1):
            tip = x + side * 11
            arrow = QPainterPath(QPointF(tip - side * 5, handle.center().y() - 5))
            arrow.lineTo(tip, handle.center().y())
            arrow.lineTo(tip - side * 5, handle.center().y() + 5)
            p.drawPath(arrow)

    def event(self, event):
        if event.type() == QEvent.DevicePixelRatioChange:       # moved to a screen with another scale
            self._redraw()
        return super().event(event)

    def _redraw(self):
        if self._image is None:
            return
        ratio = self.devicePixelRatioF()
        size = (self.frame().size() * ratio).toSize()
        if size.isEmpty():
            return
        scaled = QPixmap.fromImage(self._image).scaled(size, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        scaled.setDevicePixelRatio(ratio)
        self._scaled = scaled
        self.update()


class Viewer(QWidget):
    """Puts the panes where the pictures ask for.

    Upright photos stand side by side, with small exposures left of a large merge. Landscape photos go
    one above the other, with the exposures in a row above the merge.

    `view` is "both", "slide" or "result". The last two need two pictures; until then both panes show.
    """

    def __init__(self, before, after):
        super().__init__()
        self.before, self.after, self.view = before, after, "both"
        for pane in (before, after):
            pane.setParent(self)
            pane.changed.connect(self.arrange)

    def set_view(self, view):
        self.view = view
        self.arrange()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.arrange()

    def arrange(self):
        before, after, whole = self.before, self.after, self.rect()
        two = not after.isHidden()                          # a step about one photo hides the right pane
        pair = two and before._image is not None and after._image is not None
        view = self.view if pair or (two and self.view == "result" and after._image is not None) else "both"
        after.under = before if view == "slide" else None
        after.setFocusPolicy(Qt.ClickFocus | Qt.TabFocus if view == "slide" else Qt.NoFocus)
        if view != "slide":
            after.unsetCursor()
        exposures = len(before.frames)
        landscape = (after.shape() if two else None) or before.shape() or 0
        landscape = landscape > 1
        # Exposures alone: landscape ones in a column too, as long as they stay a useful size.
        before.columns = (None if not exposures else exposures if two and landscape else 1 if two
                          else 1 if landscape and exposures <= 3 else None)
        before.setVisible(not two or view == "both")
        around = (GAP,) * 4
        if not two or view != "both":
            self._put(before, whole, around, Qt.AlignHCenter)
            self._put(after, whole, around, Qt.AlignHCenter)
            return
        if landscape:
            half = whole.height() // 2
            if exposures:                                   # as wide as the merge below them
                shape = before.shape() or 1.5
                below = after.shape() or shape
                width = min(whole.width() - 2 * GAP, (whole.height() - 3 * GAP + GAP * (exposures - 1) / exposures / shape)
                            / (1 / exposures / shape + 1 / below))
                small, large = (width - GAP * (exposures - 1)) / exposures / shape, width / below
                half = round((whole.height() - small - large - GAP) / 2 + small + GAP / 2)
            self._put(before, whole.adjusted(0, 0, 0, half - whole.height()), (GAP, GAP, GAP, GAP // 2), Qt.AlignBottom)
            self._put(after, whole.adjusted(0, half, 0, 0), (GAP, GAP // 2, GAP, GAP), Qt.AlignTop)
            return
        half = whole.width() // 2
        if exposures:                                  # the exposures take the width their height gives them
            room, count = whole.height() - 2 * GAP, len(before.frames)
            shape = before.shape() or 1.5
            small = (room - GAP * (count - 1)) / count * shape
            large = room * (after.shape() or shape)
            space = whole.width() - 3 * GAP
            small, large = min(small, space * 0.3), min(large, space - min(small, space * 0.3))
            half = round((whole.width() - small - large - GAP) / 2 + small + GAP / 2)
        self._put(before, whole.adjusted(0, 0, half - whole.width(), 0), (GAP, GAP, GAP // 2, GAP), Qt.AlignRight)
        self._put(after, whole.adjusted(half, 0, 0, 0), (GAP // 2, GAP, GAP, GAP), Qt.AlignLeft)

    @staticmethod
    def _put(pane, rect, margins, align):
        moved = (pane.margins, pane.align) != (margins, align)
        pane.margins, pane.align = margins, align
        if pane.geometry() != rect:
            pane.setGeometry(rect)
        elif moved:
            pane._redraw()
        pane.update()
