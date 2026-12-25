"""What the window shows before a shoot is open: the start page with the last shoots, and the scan.

The recent shoots come from the runs already saved in IronCore's database, which is only read here.
"""

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QAbstractButton, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from ui.style import T, sized
from ui.widgets import AnimatedButton, ProgressBar, icon_pixmap

ASSETS = Path(__file__).parent / "assets"
SIDE, TEXT_WIDTH = 64, 380  # px: left of the text, and the start page's column
TILES = 5                   # photos shown while a folder is scanned
RECENT = 3


@dataclass(frozen=True)
class Shoot:
    folder: Path
    photos: int
    finished: int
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
                       COUNT(*), SUM(status = 'complete'), MIN(bracket_files)
                FROM jobs WHERE json_extract(settings, '$.desktop_run') IS NOT NULL
                GROUP BY 1, 2 ORDER BY batch DESC""").fetchall()
    except sqlite3.Error:
        return []
    shoots, seen = [], set()
    for key, _batch, photos, finished, files in rows:
        if key in seen:
            continue
        seen.add(key)
        frames = [Path(name) for name in json.loads(files)]
        if frames and frames[0].parent.is_dir():
            shoots.append(Shoot(frames[0].parent, photos, finished, frames[len(frames) // 2]))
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


class RecentRow(QAbstractButton):
    """One recent shoot: a small picture, its name and how far it is. Lines above and below."""

    HEIGHT, PICTURE = 70, QSize(64, 44)

    def __init__(self, shoot, last=True):
        super().__init__()
        self.shoot, self.last = shoot, last
        self._pixmap = None
        self.setText(shoot_name(shoot.folder))
        self.count = f"{shoot.photos} photo{'' if shoot.photos == 1 else 's'}, " + (
            "finished" if shoot.finished == shoot.photos else f"{shoot.finished} finished")
        self.setAccessibleName(f"{self.text()}, {self.count}")
        self.setToolTip(str(shoot.folder))
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)
        self.setAttribute(Qt.WA_Hover, True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(self.HEIGHT)

    def sizeHint(self):
        return QSize(380, self.HEIGHT)

    def set_picture(self, image):
        self._pixmap = QPixmap.fromImage(image)
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        area = QRectF(self.rect())
        p.fillRect(QRectF(0, 0, area.width(), 1), QColor(T.BORDER))
        if self.last:
            p.fillRect(QRectF(0, area.height() - 1, area.width(), 1), QColor(T.BORDER))
        well = QRectF(0, (area.height() - self.PICTURE.height()) / 2, self.PICTURE.width(), self.PICTURE.height())
        if self._pixmap is not None:
            cover(p, well, self._pixmap, y=0.4)
        else:
            p.fillRect(well, QColor(T.PANEL))
            p.drawPixmap(well.center() - QPointF(9, 9), icon_pixmap("image", T.TEXT_3, 18))
        line = QRectF(well.right() + 14, area.center().y() - 21, area.width() - well.right() - 16, 21)
        for text, colour, size, weight in ((self.text(), T.TEXT, 15.5, QFont.DemiBold),
                                           (self.count, T.TEXT_2, T.FONT_PX, QFont.Normal)):
            font = sized(self.font(), size, weight)
            font.setUnderline(weight == QFont.DemiBold and self.underMouse())
            p.setFont(font)
            p.setPen(QColor(colour))
            p.drawText(line, Qt.AlignLeft | Qt.AlignVCenter,
                       p.fontMetrics().elidedText(text, Qt.ElideMiddle, int(line.width())))
            line.translate(0, 21)
        if self.hasFocus():
            p.setPen(QPen(QColor(T.ACCENT), 1))
            p.drawRoundedRect(area.adjusted(1.5, 3.5, -1.5, -3.5), T.RADIUS, T.RADIUS)


def heading(text, name, line):
    """A page's large title and the line under it, both starting at the same left edge."""
    title, below = QLabel(text), QLabel(line)
    title.setObjectName(name)
    font = title.font()
    font.setLetterSpacing(QFont.AbsoluteSpacing, -1.2)
    title.setFont(font)
    below.setObjectName("StartLine")
    for label in (title, below):
        label.setWordWrap(True)
    return title, below


class StartPage(QWidget):
    """What to do on the left; on the right one photo's exposures and what they become."""

    folderChosen = Signal(str)          # a recent shoot was clicked

    # The pictures from back to front: (file, height and distance from the right, as shares of the page's height).
    STACK = (("start_dark.jpg", 0.5, 0.6), ("start_middle.jpg", 0.6, 0.46), ("start_bright.jpg", 0.7, 0.3),
             ("start_finished.jpg", 0.86, 0.0))
    SHAPE, RIGHT = 670 / 1192, 0.05     # width : height of the pictures; free space right of them

    def __init__(self):
        super().__init__()
        self._pictures = [QPixmap(str(ASSETS / name)) for name, _height, _right in self.STACK]
        self._drawn = {}
        self.title, self.line = heading('<p style="line-height: 82%">Open a shoot folder</p>', "StartTitle",
                                        "Choose or drop a folder of RAW photos. EstateLens groups the exposures "
                                        "and finishes each photo.")
        self.button = AnimatedButton("Choose folder", variant="primary", trailing=None)
        self.button.setObjectName("PrimaryButton")
        self.button.setCursor(Qt.PointingHandCursor)
        self.button.setFixedSize(148, 48)
        self.recent = QWidget()
        self._rows = QVBoxLayout(self.recent)
        self._rows.setContentsMargins(0, 40, 0, 0)
        self._rows.setSpacing(0)
        self.recent.setVisible(False)
        self.cards = []
        text = QWidget()
        text.setFixedWidth(TEXT_WIDTH)
        column = QVBoxLayout(text)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self.title)
        column.addSpacing(16)
        column.addWidget(self.line)
        column.addSpacing(28)
        column.addWidget(self.button, 0, Qt.AlignLeft)
        column.addWidget(self.recent)
        page = QHBoxLayout(self)
        page.setContentsMargins(SIDE, 16, 0, 16)
        page.addWidget(text, 0, Qt.AlignVCenter)
        page.addStretch(1)

    def show_shoots(self, shoots):
        for card in self.cards:
            card.hide()
            card.deleteLater()
        self.cards = []
        for shoot in shoots:
            card = RecentRow(shoot, last=shoot is shoots[-1])
            card.clicked.connect(lambda _on=False, folder=str(shoot.folder): self.folderChosen.emit(folder))
            self._rows.addWidget(card)
            self.cards.append(card)
        self.recent.setVisible(bool(shoots))

    def show_picture(self, shoot, image):
        for card in self.cards:
            if card.shoot == shoot:
                card.set_picture(image)

    def places(self):
        """Where the pictures stand. They get smaller before they would reach the text."""
        right = self.width() * (1 - self.RIGHT)
        reach = self.STACK[0][2] + self.STACK[0][1] * self.SHAPE        # the leftmost one's left edge
        unit = max(0.0, min(self.height(), (right - SIDE - TEXT_WIDTH - 40) / reach))
        return [QRectF(right - (away + tall * self.SHAPE) * unit, (self.height() - tall * unit) / 2,
                       tall * self.SHAPE * unit, tall * unit) for _name, tall, away in self.STACK]

    def paintEvent(self, _event):
        p = QPainter(self)
        ratio = self.devicePixelRatioF()
        for n, (picture, place) in enumerate(zip(self._pictures, self.places())):
            size = (place.size() * ratio).toSize()
            if picture.isNull() or size.isEmpty():
                continue
            if n not in self._drawn or self._drawn[n].size() != size:       # scaled once per size
                self._drawn[n] = picture.scaled(size, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
            p.drawPixmap(place, self._drawn[n], QRectF(self._drawn[n].rect()))


class FoundPhotos(QWidget):
    """Places for the frames of the first photos. A place stays empty until its frame has been read."""

    GAP, INNER, CAPTION = 26, 4, 36

    def __init__(self):
        super().__init__()
        self.photos = [None] * TILES        # per photo: its frames as QPixmap (None: unreadable), or None: not read yet
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def show_photos(self, photos):
        self.photos = [None if frames is None else
                       [None if image is None else QPixmap.fromImage(image) for image in frames] for frames in photos]
        self.update()

    def slot_height(self):
        column = (self.width() - self.GAP * (TILES - 1)) / TILES
        return (column - 2 * self.INNER) / 3 * 16 / 9

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.setFixedHeight(round(self.slot_height()) + self.CAPTION)       # kept free from the start, so nothing jumps

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        column, height = (self.width() - self.GAP * (TILES - 1)) / TILES, self.slot_height()
        p.setFont(sized(self.font(), T.FONT_PX))
        p.setPen(QColor(T.TEXT_2))
        for n, frames in enumerate(self.photos):
            left, count = n * (column + self.GAP), 3 if frames is None else len(frames)
            places = max(count, 3)
            width = (column - self.INNER * (places - 1)) / places
            for k in range(count):
                slot = QRectF(left + k * (width + self.INNER), 0, width, height)
                p.fillRect(slot, QColor(T.PANEL))
                if frames is not None and frames[k] is not None:
                    cover(p, slot, frames[k])
            if frames is not None:
                p.drawText(QRectF(left, height + 9, column, 22), Qt.AlignLeft | Qt.AlignVCenter, f"Photo {n + 1}")


class ScanPage(QWidget):
    """What is really known while a folder is read: the files read so far, then the frames of the photos found."""

    def __init__(self):
        super().__init__()
        self.title, self.line = heading("Scanning", "ScanTitle", "Reading capture times and grouping the frames of each photo.")
        self.found = FoundPhotos()
        self.bar = ProgressBar()
        self.bar.setTextVisible(False)
        self.bar.thickness = 12
        self.bar.setFixedHeight(12)
        self.files, self.photos = QLabel(), QLabel()
        self.photos.setObjectName("StatText")
        self.cancel = AnimatedButton("Cancel")
        self.cancel.setFixedHeight(42)
        self.cancel.setMinimumWidth(88)
        below = QHBoxLayout()
        below.setSpacing(18)
        below.addWidget(self.files)
        below.addWidget(self.photos)
        below.addStretch(1)
        below.addWidget(self.cancel)
        page = QVBoxLayout(self)
        page.setContentsMargins(SIDE, 16, SIDE, 16)
        page.setSpacing(0)
        page.addStretch(1)
        page.addWidget(self.title)
        page.addSpacing(10)
        page.addWidget(self.line)
        page.addSpacing(34)
        page.addWidget(self.found)
        page.addSpacing(20)
        page.addWidget(self.bar)
        page.addSpacing(12)
        page.addLayout(below)
        page.addStretch(1)

    def start(self, name):
        self.title.setText(f"Scanning {name}")
        self.files.clear()
        self.photos.clear()
        self.found.show_photos([None] * TILES)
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

    def show_found(self, photos):
        """`photos`: for each of the first ones its frames, dark to bright, or None while they are being read."""
        self.found.show_photos(photos)
