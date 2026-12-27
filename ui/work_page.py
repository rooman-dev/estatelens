"""The page with an open shoot: tools and photo list on the left, photos in the middle, the module
bar below them and the module's settings on the right. Panels, their places, and small drawn parts.

Measures follow docs/ui/design/estatelens_final.html. Nothing here knows about processing.
"""

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QAbstractButton, QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget,
)

from ui import motion
from ui.motion import Tween
from ui.step_previews import to_array
from ui.backdrop import SKY, Backdrops
from ui.style import T, sized
from ui.widgets import draw_ai_tag, draw_icon, paint_shadow, section_title

MARGIN = 10                 # around and between the panels
BAR_HEIGHT = 98
STAT_HEIGHT = 46
NARROW, NARROWER, LOW = 1400, 1300, 770      # window sizes below which panels get smaller; text never does


class Panel(QWidget):
    """A dark grey surface with rounded corners. WorkPage paints the shadow under it."""

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        area = QRectF(self.rect())
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(T.PANEL))
        p.drawRoundedRect(area, T.RADIUS_LG, T.RADIUS_LG)
        p.setPen(QPen(QColor(255, 255, 255, 15), 1))
        p.drawLine(QPointF(T.RADIUS_LG, 0.5), QPointF(area.width() - T.RADIUS_LG, 0.5))


# --- tools ----------------------------------------------------------------------

class ToolButton(QAbstractButton):
    """An icon with its name under it. Grey; white while it is on. No box. `ai`: with the small AI tag."""

    def __init__(self, name, icon_name, tip, checkable=False, ai=False):
        super().__init__()
        self.ai = ai
        self.setText(name)
        self.icon_name = icon_name
        self.setCheckable(checkable)
        self.setToolTip(tip)
        self.setAccessibleName(tip)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)
        self.setAttribute(Qt.WA_Hover, True)
        self.setFixedSize(58, 50)

    def sizeHint(self):
        return QSize(58, 50)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        colour = (T.TEXT_OFF if not self.isEnabled() else T.ACCENT if self.isChecked() or self.isDown()
                  else T.ICON_HOVER if self.underMouse() else T.ICON)
        p.setFont(sized(self.font(), 12, QFont.Medium))
        p.setPen(QColor(colour))
        height = 21 + 4 + 13
        top = (self.height() - height) / 2
        p.setOpacity(1.0 if self.isEnabled() else 0.7)
        draw_icon(p, (self.width() - 21) / 2, top, self.icon_name, colour, 21)
        p.drawText(QRectF(0, top + 23, self.width(), 17), Qt.AlignCenter, self.text())
        if self.ai:
            draw_ai_tag(p, QRectF(self.width() / 2 + 11, top, 16, 13), self.font(),
                        0.4 if not self.isEnabled() else 0.9 if self.underMouse() else 0.8, px=9)
        if self.hasFocus():
            p.setPen(QPen(QColor(T.ACCENT), 1))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(1.5, 0.5, -1.5, -0.5), T.RADIUS, T.RADIUS)


class ToolColumn(Panel):
    def __init__(self, *groups):
        super().__init__()
        self.buttons = [button for group in groups for button in group]
        column = QVBoxLayout(self)
        column.setContentsMargins(4, 6, 4, 6)
        column.setSpacing(4)
        for n, group in enumerate(groups):
            if n:
                line = QFrame()
                line.setObjectName("Divider")
                row = QHBoxLayout()
                row.setContentsMargins(10, 3, 10, 3)
                row.addWidget(line)
                column.addLayout(row)
            for button in group:
                column.addWidget(button)

    def fit(self, room, low):
        """Tools as high as they look best, or a little lower if `room` px do not hold them all."""
        around = self.layout().sizeHint().height() - sum(button.height() for button in self.buttons)
        height = min(42 if low else 50, (room - around) // len(self.buttons))
        for button in self.buttons:
            button.setFixedHeight(max(38, height))              # 38: the icon and its name


# --- the photo list ---------------------------------------------------------------

class PhotoCard(Panel):
    """Heading, notices and the list. As tall as its photos, up to the room there is."""

    resized = Signal()              # it wants another height

    def __init__(self, photos, *extras):
        super().__init__()
        self.list = photos
        self.count = QLabel()
        self.count.setObjectName("PhotoCount")
        head = QHBoxLayout()
        head.setContentsMargins(9, 0, 9, 0)
        head.addWidget(section_title("Photos"))
        head.addStretch(1)
        head.addWidget(self.count)
        self.extras = QVBoxLayout()
        self.extras.setContentsMargins(9, 0, 9, 0)
        self.extras.setSpacing(6)
        for extra in extras:
            self.extras.addLayout(extra) if not isinstance(extra, QWidget) else self.extras.addWidget(extra)
        column = QVBoxLayout(self)
        column.setContentsMargins(7, 12, 7, 7)
        column.setSpacing(8)
        column.addLayout(head)
        column.addLayout(self.extras)
        column.addWidget(photos, 1)
        photos.setMinimumHeight(56)
        self._soon = QTimer(self)
        self._soon.setSingleShot(True)
        self._soon.timeout.connect(self.resized)
        model = photos.model()
        for signal in (model.rowsInserted, model.rowsRemoved, model.modelReset, model.dataChanged):
            signal.connect(lambda *_: self._soon.start(0))

    def event(self, event):
        if event.type() == QEvent.LayoutRequest:        # a notice came or went
            self._soon.start(0)
        return super().event(event)

    def wanted_height(self):
        rows = self.list.content_height()
        fixed = self.layout().sizeHint().height() - self.list.sizeHint().height()
        return fixed + max(rows, 56) if self.list.count() else fixed + 190


# --- the right panel's parts --------------------------------------------------------

class Histogram(QWidget):
    """How many pixels are dark, middle and bright in red, green and blue, of the picture on screen."""

    COLOURS = ("#8A2434", "#1C7038", "#2440A8")     # added up where they overlap, so grey becomes pale

    def __init__(self):
        super().__init__()
        self.levels = None                          # 3 rows of 64 heights, 0 to 1
        self.setFixedHeight(84)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setAccessibleName("Histogram")

    def show_image(self, image):
        """Count the pixels of `image` (None: nothing on screen, so an empty box)."""
        self.levels = None
        if image is not None:
            rgb = to_array(image.scaled(240, 240, Qt.KeepAspectRatio, Qt.FastTransformation))
            counts = np.array([np.bincount(rgb[:, :, c].ravel() >> 2, minlength=64) for c in range(3)], float)
            # The ends are left out of the scale: a white window would flatten everything else.
            top = max(np.sort(row[2:62])[-3] for row in counts) or counts.max()
            self.levels = np.minimum(1, counts / top)
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        area = QRectF(self.rect())
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(T.CANVAS))
        p.drawRoundedRect(area, T.RADIUS, T.RADIUS)
        if self.levels is None:
            return
        p.setCompositionMode(QPainter.CompositionMode_Plus)
        wide, high = area.width() - 2, area.height() - 1
        for row, colour in zip(self.levels, self.COLOURS):
            points = [QPointF(1 + n / 63 * wide, high - level * high * 0.9) for n, level in enumerate(row)]
            p.setBrush(QColor(colour))
            p.drawPolygon(QPolygonF([QPointF(1, high), *points, QPointF(1 + wide, high)]))


class _SectionHead(QAbstractButton):
    def __init__(self, title):
        super().__init__()
        self.setText(title)
        self.setCheckable(True)
        self.setChecked(True)
        self.setFixedHeight(40)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)
        self.setAttribute(Qt.WA_Hover, True)
        self._turn = Tween(self, 1.0)
        self.toggled.connect(lambda on: self._turn.to(1.0 if on else 0.0, motion.PRESS))

    def sizeHint(self):
        return QSize(160, 40)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        over = self.underMouse()
        p.save()
        p.translate(19, 20)
        p.rotate(90 * self._turn.value)
        p.setPen(QPen(QColor(T.ACCENT if over else T.TEXT_2), 1.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPolyline([QPointF(-2, -4.5), QPointF(2.5, 0), QPointF(-2, 4.5)])
        p.restore()
        p.setFont(sized(self.font(), T.FONT_PX, QFont.DemiBold))
        p.setPen(QColor(T.TEXT))
        p.drawText(QRectF(34, 0, self.width() - 40, 40), Qt.AlignLeft | Qt.AlignVCenter, self.text())
        if self.hasFocus():
            p.setPen(QPen(QColor(T.ACCENT), 1))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5), T.RADIUS, T.RADIUS)


class Section(QFrame):
    """A group in the right panel that folds away with a click on its heading."""

    def __init__(self, title):
        super().__init__()
        self.setObjectName("Section")
        self.head, self.body = _SectionHead(title), QWidget()
        self.aside = QHBoxLayout(self.head)         # at the right end of the heading
        self.aside.setContentsMargins(120, 0, 8, 0)
        self.aside.setSpacing(4)
        self.aside.addStretch(1)
        self.box = QVBoxLayout(self.body)
        self.box.setContentsMargins(13, 0, 13, 12)
        self.box.setSpacing(8)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self.head)
        column.addWidget(self.body)
        self.head.toggled.connect(self.body.setVisible)


# --- the card that explains a module --------------------------------------------------

class ModuleTip(QWidget):
    """A white card above a module while the mouse is on it: its name and what it does."""

    WIDTH, DELAY = 250, 220

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self._name = self._module = self._text = ""
        self._arrow = 0
        self._shown = Tween(self)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(self.DELAY)
        self._timer.timeout.connect(self._appear)
        self.hide()

    def announce(self, step, cell):
        """Show the card for `step` above the widget `cell` in a moment."""
        self._name, self._module, self._text = step.name, step.module, step.sentence
        lines = QFontMetrics(sized(self.font(), T.SMALL_PX)).boundingRect(
            0, 0, self.WIDTH - 28, 1000, Qt.AlignLeft | Qt.TextWordWrap, self._text).height()
        height = 11 + 21 + 3 + lines + 12
        middle = cell.mapTo(self.parentWidget(), cell.rect().center()).x()
        top = cell.mapTo(self.parentWidget(), cell.rect().topLeft()).y()
        x = max(MARGIN, min(self.parentWidget().width() - self.WIDTH - MARGIN, middle - self.WIDTH // 2))
        around = 16                                     # room for the shadow
        self._card = QRectF(around, around, self.WIDTH, height)
        self._arrow = middle - x + around
        self.setGeometry(x - around, top - 6 - height - around, self.WIDTH + 2 * around, height + 2 * around)
        self._timer.start()

    def leave(self):
        self._timer.stop()
        self.hide()

    def _appear(self):
        self._shown.set(0.0)
        self.show()
        self.raise_()
        self._shown.to(1.0, 140)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setOpacity(self._shown.value)
        card = self._card
        paint_shadow(p, card, 8, blur=14, drop=4, strength=0.5)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(T.ACCENT))
        p.drawRoundedRect(card, 8, 8)
        p.drawPolygon(QPolygonF([QPointF(self._arrow - 7, card.bottom() - 0.5), QPointF(self._arrow + 7, card.bottom() - 0.5),
                                 QPointF(self._arrow, card.bottom() + 7)]))
        name = sized(self.font(), 15, QFont.DemiBold)
        line = QRectF(card.left() + 14, card.top() + 11, card.width() - 28, 21)
        p.setFont(name)
        p.setPen(QColor(T.ACCENT_INK))
        p.drawText(line, Qt.AlignLeft | Qt.AlignVCenter, self._name)
        plain = sized(self.font(), T.SMALL_PX)
        after = p.fontMetrics().horizontalAdvance(self._name) + 7
        p.setFont(plain)
        p.setPen(QColor("#5A6070"))
        p.drawText(line.adjusted(after, 0, 0, 0), Qt.AlignLeft | Qt.AlignVCenter, self._module)
        p.setPen(QColor(T.ACCENT_INK))
        p.drawText(QRectF(line.left(), line.bottom() + 3, line.width(), card.height()), Qt.AlignLeft | Qt.TextWordWrap, self._text)


# --- the page -------------------------------------------------------------------------

class WorkPage(QWidget):
    """Places the panels over the ground the photos stand on."""

    def __init__(self, tools, photos, viewer, stat, bar, panel):
        super().__init__()
        self.tools, self.photos, self.viewer, self.stat, self.bar, self.panel = tools, photos, viewer, stat, bar, panel
        self.panels = (tools, photos, bar, panel)
        for part in (viewer, stat, *self.panels):
            part.setParent(self)
        self.tip = ModuleTip(self)
        self._backdrops, self._behind = Backdrops(), None
        photos.resized.connect(self.place)

    def set_backdrop(self, key=None, picture=None, look=SKY):
        """The picture behind the photos, or the plain ground. `picture` is a function that returns it."""
        old = self._behind and self._behind[0]
        self._behind = None if key is None else (key, picture, look)
        if key != old:
            self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.place()

    def place(self):
        width, height = self.width(), self.height()
        window = self.window().height()
        narrow, low = width <= NARROW, window < LOW
        left = 176 if width <= NARROWER else 196 if narrow else 226
        right = 296 if narrow else 326
        room = height - BAR_HEIGHT - 3 * MARGIN
        self.tools.fit(room, low)
        self.panel.set_low(low)
        self.photos.list.set_low(low)
        self.tools.setGeometry(MARGIN, MARGIN, 66, self.tools.layout().sizeHint().height())
        x = MARGIN + 66 + MARGIN
        self.photos.setGeometry(x, MARGIN, left, min(room, self.photos.wanted_height()))
        end = width - right - 2 * MARGIN
        self.panel.setGeometry(end + MARGIN, MARGIN, right, height - 2 * MARGIN)
        self.bar.setGeometry(MARGIN, height - BAR_HEIGHT - MARGIN, end - MARGIN, BAR_HEIGHT)
        x += left
        stat = height - BAR_HEIGHT - 2 * MARGIN - STAT_HEIGHT
        self.stat.setGeometry(x, stat, end - x, STAT_HEIGHT)
        self.viewer.setGeometry(x - 6, 2, end - x + 6, stat)
        self.update()

    def photo_area(self):
        """Between the photo list and the right panel, above the line under the photos."""
        left = self.photos.geometry().right() + 1
        return QRect(left, 0, self.panel.x() - left, self.stat.y())

    def paintEvent(self, _event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(T.CANVAS))
        if self._behind is not None:
            behind = self._backdrops.get(self._behind[0], self.size() * self.devicePixelRatioF(), *self._behind[1:])
            if behind is not None:
                p.setRenderHint(QPainter.SmoothPixmapTransform)
                p.drawPixmap(self.rect(), behind)
        for panel in self.panels:
            if panel.isVisible():
                paint_shadow(p, QRectF(panel.geometry()), T.RADIUS_LG, blur=20, drop=8, strength=0.5)
