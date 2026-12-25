"""What the window shows before a shoot is open: the start page with the last shoots, and the scan.

The recent shoots come from the runs already saved in IronCore's database, which is only read here.
"""

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QAbstractButton, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from ui.style import T, sized
from ui.widgets import AnimatedButton, ProgressBar, icon_pixmap

BACKDROP = Path(__file__).parent / "assets" / "start.jpg"
COLUMN = 640                # px: the width of what stands on these pages
TILES = 5                   # found photos shown while a folder is scanned
RECENT = 3


@dataclass(frozen=True)
class Shoot:
    folder: Path
    photos: int
    picture: Path       # the frame its small picture is made from


def shoot_name(folder):
    """The folder's name; for a "raw" folder, the name of the shoot around it."""
    folder = Path(folder)
    return folder.parent.name if folder.name.lower() == "raw" else folder.name


def recent_shoots(db_path, limit=RECENT):
    """The last shoots processed in the app whose folder still exists, newest first. Never writes."""
    if not Path(db_path).is_file():
        return []
    try:
        with closing(sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True, timeout=2)) as conn:
            rows = conn.execute("""
                SELECT json_extract(settings, '$.desktop_folder'), json_extract(settings, '$.desktop_run') AS batch,
                       COUNT(*), MIN(bracket_files)
                FROM jobs WHERE json_extract(settings, '$.desktop_run') IS NOT NULL
                GROUP BY 1, 2 ORDER BY batch DESC""").fetchall()
    except sqlite3.Error:
        return []
    shoots, seen = [], set()
    for key, _batch, photos, files in rows:
        if key in seen:
            continue
        seen.add(key)
        frames = [Path(name) for name in json.loads(files)]
        if frames and frames[0].parent.is_dir():
            shoots.append(Shoot(frames[0].parent, photos, frames[len(frames) // 2]))
        if len(shoots) == limit:
            break
    return shoots


class RecentSignals(QObject):
    found = Signal(object)              # [Shoot]
    picture = Signal(object, object)    # Shoot, QImage


class RecentTask(QRunnable):
    """Reads the recent shoots and their pictures away from the window's own thread."""

    def __init__(self, db_path, load_picture, signals):
        super().__init__()
        self.db_path, self.load_picture, self.signals = db_path, load_picture, signals

    def run(self):
        shoots = recent_shoots(self.db_path)
        self.signals.found.emit(shoots)
        for shoot in shoots:
            try:
                self.signals.picture.emit(shoot, self.load_picture(shoot.picture))
            except Exception:
                pass                    # the row stays without a picture


def cover(p, area, pixmap, x=0.5, y=0.5):
    """Fill `area` with the picture, cutting off what doesn't fit; x and y say which part is kept."""
    scale = max(area.width() / pixmap.width(), area.height() / pixmap.height())
    w, h = area.width() / scale, area.height() / scale
    p.drawPixmap(area, pixmap, QRectF((pixmap.width() - w) * x, (pixmap.height() - h) * y, w, h))


class RecentCard(QAbstractButton):
    PICTURE, TEXT = 130, 62

    def __init__(self, shoot):
        super().__init__()
        self.shoot = shoot
        self._pixmap = None
        self.setText(shoot_name(shoot.folder))
        self.count = f"{shoot.photos} photo{'' if shoot.photos == 1 else 's'}"
        self.setAccessibleName(f"{self.text()}, {self.count}")
        self.setToolTip(str(shoot.folder))
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)
        self.setAttribute(Qt.WA_Hover, True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMaximumWidth(300)
        self.setFixedHeight(self.PICTURE + self.TEXT)

    def sizeHint(self):
        return QSize(300, self.height())

    def set_picture(self, image):
        self._pixmap = QPixmap.fromImage(image)
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        area = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        shape = QPainterPath()
        shape.addRoundedRect(area, T.RADIUS, T.RADIUS)
        p.setClipPath(shape)
        p.fillRect(area, QColor(T.PANEL))
        well = QRectF(area.left(), area.top(), area.width(), self.PICTURE)
        if self._pixmap is not None:
            cover(p, well, self._pixmap, y=0.4)
        else:
            p.drawPixmap(well.center() - QPointF(9, 9), icon_pixmap("image", T.TEXT_3, 18))
        p.setClipping(False)
        line = QRectF(area.left() + 14, well.bottom() + 9, area.width() - 28, 21)
        for text, colour, size, weight in ((self.text(), T.TEXT, T.FONT_PX, QFont.DemiBold),
                                           (self.count, T.TEXT_2, T.SMALL_PX, QFont.Normal)):
            p.setFont(sized(self.font(), size, weight))
            p.setPen(QColor(colour))
            p.drawText(line, Qt.AlignLeft | Qt.AlignVCenter,
                       p.fontMetrics().elidedText(text, Qt.ElideMiddle, int(line.width())))
            line.translate(0, 21)
        if self.underMouse() or self.hasFocus():
            p.setPen(QPen(QColor(T.ACCENT), 2))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(area, T.RADIUS, T.RADIUS)


class _SkyPage(QWidget):
    """A column in the middle of the window, over a darkened evening sky."""

    def __init__(self, title, line):
        super().__init__()
        self._sky, self._drawn = QPixmap(str(BACKDROP)), None
        self.title, self.line = QLabel(title), QLabel(line)
        self.title.setObjectName("StartTitle")
        self.line.setObjectName("StartLine")
        middle = QWidget()
        middle.setMaximumWidth(COLUMN)
        self.column = QVBoxLayout(middle)
        self.column.setContentsMargins(0, 0, 0, 0)
        self.column.setSpacing(0)
        self.column.addWidget(self.title)
        self.column.addSpacing(10)
        self.column.addWidget(self.line)
        across = QHBoxLayout()
        across.addStretch(1)
        across.addWidget(middle, 1000)
        across.addStretch(1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 16, 24, 16)
        outer.addStretch(1)
        outer.addLayout(across)
        outer.addStretch(1)

    def paintEvent(self, _event):
        ratio = self.devicePixelRatioF()
        if self._drawn is None or self._drawn.size() != self.size() * ratio:        # made once per size
            self._drawn = QPixmap(self.size() * ratio)
            self._drawn.setDevicePixelRatio(ratio)
            self._drawn.fill(QColor(T.CANVAS))
            p, area = QPainter(self._drawn), QRectF(self.rect())
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            if not self._sky.isNull():
                cover(p, area, self._sky, y=1)
            shade = QLinearGradient(area.topLeft(), area.topRight())
            for at, alpha in ((0, 0xE0), (0.55, 0xA8), (1, 0x40)):
                shade.setColorAt(at, QColor(8, 9, 12, alpha))
            p.fillRect(area, shade)
            p.end()
        QPainter(self).drawPixmap(0, 0, self._drawn)


class StartPage(_SkyPage):
    folderChosen = Signal(str)          # a recent shoot was clicked

    def __init__(self):
        super().__init__("Open a shoot folder",
                         "Choose or drop a folder of RAW, TIFF or JPEG photos. EstateLens groups them for you.")
        self.button = AnimatedButton("Choose folder", variant="primary", trailing=None)
        self.button.setObjectName("PrimaryButton")
        self.button.setCursor(Qt.PointingHandCursor)
        self.button.setFixedHeight(48)
        self.column.addSpacing(24)
        self.column.addWidget(self.button, 0, Qt.AlignLeft)
        self.recent = QWidget()
        self._cards = QHBoxLayout(self.recent)
        self._cards.setContentsMargins(0, 36, 0, 0)
        self._cards.setSpacing(14)
        self._cards.setAlignment(Qt.AlignLeft)
        self.recent.setVisible(False)
        self.column.addWidget(self.recent)
        self.cards = []

    def show_shoots(self, shoots):
        for card in self.cards:
            card.deleteLater()
        self.cards = []
        for shoot in shoots:
            card = RecentCard(shoot)
            card.clicked.connect(lambda _on=False, folder=str(shoot.folder): self.folderChosen.emit(folder))
            self._cards.addWidget(card)
            self.cards.append(card)
        self.recent.setVisible(bool(shoots))

    def show_picture(self, shoot, image):
        for card in self.cards:
            if card.shoot == shoot:
                card.set_picture(image)


class FoundPhotos(QWidget):
    """The first photos of the shoot: an empty place each, until its picture is loaded."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(86)             # kept free from the start, so nothing jumps
        self.pictures = []                  # QPixmap or None

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        width = (self.width() - 9 * (TILES - 1)) / TILES
        for i, pixmap in enumerate(self.pictures):
            tile = QRectF(i * (width + 9), 0, width, self.height())
            p.fillRect(tile, QColor(20, 18, 24, 170))
            if pixmap is not None:
                cover(p, tile, pixmap)


class ScanPage(_SkyPage):
    """What is really known while a folder is read: the files read so far, then the photos found."""

    def __init__(self):
        super().__init__("Scanning", "Reading capture times and grouping the frames of each photo.")
        self.bar = ProgressBar()
        self.bar.setTextVisible(False)
        self.bar.thickness = 12
        self.bar.setFixedHeight(12)
        self.files, self.photos, self.found = QLabel(), QLabel(), FoundPhotos()
        self.cancel = AnimatedButton("Cancel")
        self.cancel.setFixedHeight(42)
        self.cancel.setMinimumWidth(92)
        below = QHBoxLayout()
        below.addWidget(self.files)
        below.addStretch(1)
        below.addWidget(self.photos)
        self.column.addSpacing(26)
        self.column.addWidget(self.bar)
        self.column.addSpacing(12)
        self.column.addLayout(below)
        self.column.addSpacing(26)
        self.column.addWidget(self.found)
        self.column.addSpacing(26)
        self.column.addWidget(self.cancel, 0, Qt.AlignLeft)

    def start(self, name):
        self.title.setText(f"Scanning {name}")
        self.files.clear()
        self.photos.clear()
        self.show_found([])
        self.bar.setMaximum(1)
        self.bar.setValue(0)
        self.cancel.setEnabled(True)
        self.cancel.setText("Cancel")

    def show_read(self, read, total):
        self.bar.setMaximum(max(total, 1))
        self.bar.setValue(read)
        self.files.setText(f"{read} of {total} file{'' if total == 1 else 's'} read")

    def show_count(self, photos):
        """Known only after all files are read and grouped."""
        self.photos.setText(f"{photos} photo{'' if photos == 1 else 's'} found")

    def show_found(self, pictures):
        self.found.pictures = pictures
        self.found.update()
