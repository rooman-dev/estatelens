"""
ui/compare.py — the before/after comparison popup.

Display only: it is handed two QImages (the middle exposure and the processed photo,
from the window's preview cache) and draws them. Nothing here reads files, writes files
or changes processing.

The two photos do not share a frame: LumaMerge lines the frames up to one of them and
TrueVertical rotates, keystones and crops the result. So before they are drawn on top of
each other, line_up() finds matching points in both (OpenCV SIFT), works out the warp
between them (a homography) and warps the before photo onto the result's pixels. Then
edges continue straight across the divider. If the photos can't be matched reliably,
each is shown whole at its own size instead, and the popup says so.

CompareCanvas shows both photos in one frame, split by a vertical divider: before on
the left of the divider, after on the right. While the mouse is over the canvas the
divider follows it, as on compressor.io; the arrow keys move it too. CompareDialog is
the modal popup around it.
"""

import cv2
import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QFontMetrics, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from ui import motion
from ui.motion import Tween
from ui.style import T, label_font
from ui.widgets import AnimatedButton, icon, icon_pixmap


# --- lining the before photo up with the result ---------------------------------

MIN_INLIERS = 25          # fewer matched points that agree than this: don't trust the warp


def qimage_to_rgb(image):
    """QImage -> H x W x 3 uint8 RGB array (a copy)."""
    image = image.convertToFormat(QImage.Format_RGB888)
    w, h, stride = image.width(), image.height(), image.bytesPerLine()
    data = np.frombuffer(image.constBits(), np.uint8, count=stride * h).reshape(h, stride)
    return data[:, : w * 3].reshape(h, w, 3).copy()


def rgb_to_qimage(rgb):
    rgb = np.ascontiguousarray(rgb)
    h, w, _ = rgb.shape
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def line_up(before, after):
    """Warp `before` (QImage) onto `after`'s pixels so the two share one frame.

    Returns (QImage the size of `after`, number of matched points that agree), or
    (None, count) when the match is not trustworthy. Display only.
    """
    b, a = qimage_to_rgb(before), qimage_to_rgb(after)
    # The two are exposed very differently (one frame vs. the HDR result), so even out
    # local contrast first; SIFT then finds the same corners in both.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_b = clahe.apply(cv2.cvtColor(b, cv2.COLOR_RGB2GRAY))
    gray_a = clahe.apply(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY))
    sift = cv2.SIFT_create(nfeatures=4000)
    kb, db = sift.detectAndCompute(gray_b, None)
    ka, da = sift.detectAndCompute(gray_a, None)
    if db is None or da is None or len(kb) < MIN_INLIERS or len(ka) < MIN_INLIERS:
        return None, 0
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(db, da, k=2)
    good = [m for m, n in (pair for pair in pairs if len(pair) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < MIN_INLIERS:
        return None, len(good)
    src = np.float32([kb[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([ka[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    warp, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    agree = int(mask.sum()) if mask is not None else 0
    if warp is None or agree < MIN_INLIERS or agree < 0.3 * len(good):
        return None, agree
    # Sanity check: the before frame must land as a plain, untwisted shape of a sensible size.
    h, w = b.shape[:2]
    corners = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), warp)
    area = abs(cv2.contourArea(corners))
    if not cv2.isContourConvex(corners) or not 0.4 < area / (a.shape[0] * a.shape[1]) < 4.0:
        return None, agree
    warped = cv2.warpPerspective(b, warp, (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT)
    return rgb_to_qimage(warped), agree


class LineUpSignals(QObject):
    ready = Signal(object, object, int)      # cache key, lined-up QImage or None, matched points


class LineUpTask(QRunnable):
    """Runs line_up() on Qt's shared thread pool (it takes about half a second)."""

    def __init__(self, key, before, after, signals):
        super().__init__()
        self.key, self.before, self.after, self.signals = key, before, after, signals

    def run(self):
        try:
            image, agree = line_up(self.before, self.after)
        except Exception:
            image, agree = None, 0
        self.signals.ready.emit(self.key, image, agree)


# --- the canvas -------------------------------------------------------------------

class CompareCanvas(QWidget):
    """Before and after in the same place, split by a divider that follows the mouse.

    The frame takes the processed photo's shape. Each photo is drawn whole, fitted into the
    frame and never zoomed. Given a lined-up before photo (same size as after, from
    line_up()) the two match pixel for pixel.
    """

    splitChanged = Signal(float)
    MARGIN = 0

    def __init__(self, parent=None):
        super().__init__(parent)
        self._before = self._after = None       # QImage
        self._cache = {}                        # (which, size) -> QPixmap
        self._message = "Loading the photos…"
        self._split = Tween(self, 0.5)          # 0 = all after, 1 = all before
        self._hover = Tween(self)               # the handle grows a little while the mouse is over
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)     # arrow keys move the divider
        self.setCursor(Qt.SizeHorCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(320, 240)
        self.setAccessibleName("Before and after comparison")

    # --- content ---
    def set_images(self, before, after):
        self._before, self._after = before, after
        self._cache = {}
        self._message = ""
        self.update()

    def set_message(self, text):
        """Show a line of text instead of the photos (loading, or why they can't be shown)."""
        self._before = self._after = None
        self._cache = {}
        self._message = text
        self.update()

    def has_images(self):
        return self._before is not None and self._after is not None

    def split(self):
        return self._split.value

    def set_split(self, value, ms=0):
        value = max(0.0, min(1.0, float(value)))
        if ms:
            self._split.to(value, ms)
        else:
            self._split.set(value)
        self.setAccessibleDescription(f"Before shown on the left {round(value * 100)} percent")
        self.splitChanged.emit(value)

    # --- geometry ---
    def frame(self):
        """Where the photos are drawn: the processed photo's shape, fitted and centred."""
        area = QRectF(self.rect()).adjusted(self.MARGIN, self.MARGIN, -self.MARGIN, -self.MARGIN)
        if self._after is None or self._after.isNull():
            return area
        w, h = self._after.width(), self._after.height()
        scale = min(area.width() / w, area.height() / h)
        fw, fh = w * scale, h * scale
        return QRectF(area.center().x() - fw / 2, area.center().y() - fh / 2, fw, fh)

    def _pixmap(self, which, frame):
        """The photo scaled to fit inside `frame`, whole. Cached per size."""
        key = (which, round(frame.width()), round(frame.height()))
        if key not in self._cache:
            image = self._after if which == "after" else self._before
            ratio = self.devicePixelRatioF()
            target = QSize(round(frame.width() * ratio), round(frame.height() * ratio))
            mode = Qt.KeepAspectRatio              # whole photo, never zoomed or cropped
            pix = QPixmap.fromImage(image).scaled(target, mode, Qt.SmoothTransformation)
            pix.setDevicePixelRatio(ratio)
            self._cache = {k: v for k, v in self._cache.items() if k[0] != which}
            self._cache[key] = pix
        return self._cache[key]

    # --- input ---
    def _follow(self, x):
        frame = self.frame()
        if frame.width() > 0:
            self.set_split((x - frame.left()) / frame.width())

    def mouseMoveEvent(self, event):
        self._follow(event.position().x())       # no click needed: the divider follows the cursor
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):
        self._follow(event.position().x())
        self.setFocus(Qt.MouseFocusReason)
        super().mousePressEvent(event)

    def enterEvent(self, event):
        self._hover.to(1.0, motion.HOVER_IN)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hover.to(0.0, motion.HOVER_OUT)   # the divider stays where the mouse left it
        super().leaveEvent(event)

    def keyPressEvent(self, event):
        step = 0.10 if event.modifiers() & Qt.ShiftModifier else 0.02
        key = event.key()
        if key == Qt.Key_Left:
            self.set_split(self._split.value - step, motion.HOVER_OUT)
        elif key == Qt.Key_Right:
            self.set_split(self._split.value + step, motion.HOVER_OUT)
        elif key == Qt.Key_Home:
            self.set_split(0.0, motion.PANEL)
        elif key == Qt.Key_End:
            self.set_split(1.0, motion.PANEL)
        else:
            super().keyPressEvent(event)

    # --- painting ---
    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        area = QRectF(self.rect())
        well = QPainterPath()
        well.addRoundedRect(area, T.RADIUS_LG, T.RADIUS_LG)
        p.fillPath(well, QColor(T.CANVAS))

        if not self.has_images():
            p.setPen(QColor(T.TEXT_2))
            p.drawPixmap(int(area.center().x() - 16), int(area.center().y() - 40), icon_pixmap("image", T.TEXT_OFF, 32))
            p.drawText(area.adjusted(24, 10, -24, 0), Qt.AlignCenter | Qt.TextWordWrap, self._message)
            return

        frame = self.frame()
        x = frame.left() + frame.width() * self._split.value
        clip = QPainterPath()
        clip.addRoundedRect(frame, T.RADIUS, T.RADIUS)

        # Before on the left of the divider, after on the right, both in the same frame.
        p.save()
        p.setClipPath(clip)
        before = self._pixmap("before", frame)
        after = self._pixmap("after", frame)
        ratio = before.devicePixelRatio() or 1.0
        bw, bh = before.width() / ratio, before.height() / ratio
        p.setClipRect(QRectF(frame.left(), frame.top(), x - frame.left(), frame.height()), Qt.IntersectClip)
        p.drawPixmap(QRectF(frame.center().x() - bw / 2, frame.center().y() - bh / 2, bw, bh), before,
                     QRectF(before.rect()))
        p.restore()
        p.save()
        p.setClipPath(clip)
        p.setClipRect(QRectF(x, frame.top(), frame.right() - x, frame.height()), Qt.IntersectClip)
        p.drawPixmap(frame, after, QRectF(after.rect()))
        p.restore()

        # Labels in the top corners; each fades as the divider reaches it.
        tag_font = label_font(12, self.font())
        fm = QFontMetrics(tag_font)
        p.setFont(tag_font)
        for text, left in (("BEFORE", True), ("AFTER", False)):
            w = fm.horizontalAdvance(text) + 22
            tag = QRectF(frame.left() + 14 if left else frame.right() - 14 - w, frame.top() + 14, w, 26)
            room = (x - tag.right()) if left else (tag.left() - x)
            alpha = max(0.0, min(1.0, (room - 8) / 40))
            if alpha <= 0:
                continue
            p.setOpacity(alpha)
            back = QColor(T.APP)
            back.setAlphaF(0.78)
            p.setPen(Qt.NoPen)
            p.setBrush(back)
            p.drawRoundedRect(tag, 13, 13)
            p.setPen(QColor(T.TEXT if left else T.ACCENT_TEXT))
            p.drawText(tag, Qt.AlignCenter, text)
        p.setOpacity(1.0)

        # The divider and its handle.
        shadow = QColor(0, 0, 0, 90)
        p.setPen(QPen(shadow, 4))
        p.drawLine(QPointF(x, frame.top()), QPointF(x, frame.bottom()))
        p.setPen(QPen(QColor(T.TEXT), 2))
        p.drawLine(QPointF(x, frame.top()), QPointF(x, frame.bottom()))
        r = 19 + 2 * self._hover.value
        c = QPointF(x, frame.center().y())
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 80))
        p.drawEllipse(QPointF(c.x(), c.y() + 2), r + 1, r + 1)
        p.setBrush(QColor(T.ACCENT))
        p.drawEllipse(c, r, r)
        p.setPen(QPen(QColor(T.ACCENT_INK), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        for side in (-1, 1):                     # a chevron each way: it can move left and right
            tip = c.x() + side * 9
            arrow = QPainterPath(QPointF(tip - side * 4, c.y() - 5))
            arrow.lineTo(tip, c.y())
            arrow.lineTo(tip - side * 4, c.y() + 5)
            p.drawPath(arrow)
        if self.hasFocus():
            p.setPen(QPen(QColor(T.TEXT), 2))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(c, r + 4, r + 4)


class _Card(QWidget):
    """The popup's panel: a rounded, raised surface with a soft shadow."""

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(QColor(T.BORDER_STRONG), 1))
        p.setBrush(QColor(T.PANEL))
        p.drawRoundedRect(r, 20, 20)


class CompareDialog(QDialog):
    """A modal popup over the main window with the comparison canvas.

    It covers the window, dims it, and fades in. Esc, the Close button or a click on the
    dimmed area closes it. set_images() / set_message() fill the canvas; the window does
    the loading.
    """

    HINT = "Move the mouse over the photo: before is left of the line, after is right. ← → keys move it too."

    def __init__(self, parent, index, title, subtitle, lined_up=None):
        super().__init__(parent, Qt.Dialog | Qt.FramelessWindowHint)
        self.index = index
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self.setModal(True)
        self.setWindowTitle(title)
        self._shown = Tween(self)               # 0 -> 1 as it opens: fades the popup in and lifts the card
        self._shown._anim.valueChanged.connect(self._on_shown)
        self._shown._anim.finished.connect(self._after_animation)
        self._closing = False

        self.card = _Card(self)
        self.title_label = QLabel(title)
        # Set in the stylesheet: the app-wide QSS font-size would override a QFont set in code.
        families = ", ".join(f'"{f}"' for f in T.FONT_DISPLAY)
        self.title_label.setStyleSheet(f"color: {T.TEXT}; background: transparent; font-family: {families}; "
                                       f"font-size: 20px; font-weight: 800; letter-spacing: -0.4px;")
        self.subtitle_label = QLabel(subtitle)
        self.subtitle_label.setStyleSheet(f"color: {T.TEXT_2}; background: transparent; font-size: 12px;")
        self.close_button = AnimatedButton("Close", variant="tool")
        self.close_button.setIcon(icon("close", T.TEXT))
        self.close_button.setToolTip("Close (Esc)")
        self.close_button.clicked.connect(self.close_animated)
        self.canvas = CompareCanvas()
        self._lined_up = lined_up if lined_up is not None else {}   # shared cache: key -> (QImage or None, points)
        self._pending = None                    # key being lined up now
        self._line_up_signals = LineUpSignals()
        self._line_up_signals.ready.connect(self._on_lined_up)
        self.hint_label = QLabel(self.HINT)
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet(f"color: {T.TEXT_3}; background: transparent; font-size: 12px;")
        self.info_label = QLabel("")
        self.info_label.setStyleSheet(f"color: {T.TEXT_2}; background: transparent; font-size: 12px;")
        self.info_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        head = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(self.title_label)
        titles.addWidget(self.subtitle_label)
        head.addLayout(titles, 1)
        head.addWidget(self.close_button, 0, Qt.AlignTop)
        foot = QHBoxLayout()
        foot.addWidget(self.hint_label, 1)
        foot.addWidget(self.info_label)
        layout = QVBoxLayout(self.card)
        layout.setContentsMargins(24, 20, 24, 18)
        layout.setSpacing(14)
        layout.addLayout(head)
        layout.addWidget(self.canvas, 1)
        layout.addLayout(foot)

        self._cover_parent()

    # --- content ---
    def set_images(self, before, after, info=""):
        """Show a before/after pair: lined up first (on a pool thread) unless already cached."""
        self.info_label.setText(info)
        key = (before.cacheKey(), after.cacheKey())
        self._before, self._after = before, after
        if key in self._lined_up:
            self._show(key)
            return
        self._pending = key
        self.canvas.set_message("Lining up the two photos…")
        QThreadPool.globalInstance().start(LineUpTask(key, before, after, self._line_up_signals))

    def _on_lined_up(self, key, image, agree):
        self._lined_up[key] = (image, agree)
        while len(self._lined_up) > 8:          # a few brackets' worth; each is one preview-sized image
            self._lined_up.pop(next(iter(self._lined_up)))
        if key == self._pending:
            self._show(key)

    def _show(self, key):
        image, agree = self._lined_up[key]
        self._pending = None
        if image is not None:
            self.canvas.set_images(image, self._after)
            self.hint_label.setText(f"Lined up on {agree} matching points, so edges continue across the line. "
                                    + self.HINT)
        else:
            self.canvas.set_images(self._before, self._after)
            self.hint_label.setText("Couldn't line the two photos up exactly, so each is shown whole at its own "
                                    "size. " + self.HINT)

    def lined_up(self):
        """True once the canvas shows a lined-up pair."""
        key = (self._before.cacheKey(), self._after.cacheKey()) if getattr(self, "_after", None) else None
        return key in self._lined_up and self._lined_up[key][0] is not None

    def set_message(self, text):
        self.canvas.set_message(text)

    # --- placement and motion ---
    def _cover_parent(self):
        window = self.parentWidget().window()
        top_left = window.mapToGlobal(window.rect().topLeft())
        self.setGeometry(top_left.x(), top_left.y(), window.width(), window.height())
        self._place_card()

    def _place_card(self):
        w = min(self.width() - 64, 1280)
        h = min(self.height() - 64, 900)
        lift = round(14 * (1 - self._shown.value))
        self.card.setGeometry((self.width() - w) // 2, (self.height() - h) // 2 + lift, w, h)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place_card()

    def showEvent(self, event):
        super().showEvent(event)
        self.canvas.setFocus(Qt.OtherFocusReason)
        self._shown.set(0.0)
        self._on_shown()
        self._shown.to(1.0, motion.PANEL)
        self._on_shown()                        # reduced motion: it is already at 1

    def _on_shown(self, *_):
        self.setWindowOpacity(max(0.0, min(1.0, self._shown.value)))
        self._place_card()

    def close_animated(self):
        if self._closing:
            return
        self._closing = True
        self._shown.to(0.0, motion.HOVER_OUT)
        if not self._shown.running():
            self.accept()

    def _after_animation(self):
        if self._closing:
            self.accept()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.close_animated()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event):
        if not self.card.geometry().contains(event.position().toPoint()):
            self.close_animated()               # a click on the dimmed window closes the popup
            return
        super().mousePressEvent(event)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0, 158))   # dims the window behind; fades in with the popup
