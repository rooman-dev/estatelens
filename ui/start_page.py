"""What the window shows before a folder is open: one place to drop a folder, and the last shoots.

The recent shoots come from the runs already saved in IronCore's database, which is only read here.
"""

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QAbstractButton, QFrame, QLabel, QSizePolicy, QVBoxLayout, QWidget

from ui.style import T, pt
from ui.widgets import AnimatedButton, FolderCard, icon_pixmap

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


class RecentRow(QAbstractButton):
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
        self.setFixedHeight(60)

    def sizeHint(self):
        return QSize(400, 60)

    def set_picture(self, image):
        self._pixmap = QPixmap.fromImage(image)
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        area = QRectF(self.rect())
        if self.underMouse() or self.isDown():
            p.fillRect(area, QColor(T.PRESSED if self.isDown() else T.HOVER))
        p.setPen(QColor(T.BORDER))
        p.drawLine(area.bottomLeft() - QPointF(0, 1), area.bottomRight() - QPointF(0, 1))
        well = QRectF(8, 7, 68, 45)
        if self._pixmap is not None:
            w, h = self._pixmap.width(), self._pixmap.height()
            scale = max(well.width() / w, well.height() / h)
            part_w, part_h = well.width() / scale, well.height() / scale
            p.drawPixmap(well, self._pixmap, QRectF((w - part_w) / 2, (h - part_h) / 2, part_w, part_h))
        else:
            p.drawPixmap(int(well.center().x() - 9), int(well.center().y() - 9), icon_pixmap("image", T.TEXT_3, 18))
        bold, small = QFont(self.font()), QFont(self.font())
        bold.setPointSizeF(pt(14.5))
        bold.setWeight(QFont.DemiBold)
        small.setPointSizeF(pt(13.5))
        line = QRectF(90, 0, area.width() - 102, area.height())
        p.setFont(small)
        p.setPen(QColor(T.TEXT_2))
        p.drawText(line, Qt.AlignRight | Qt.AlignVCenter, self.count)
        room = line.width() - QFontMetrics(small).horizontalAdvance(self.count) - 12
        p.setFont(bold)
        p.setPen(QColor(T.TEXT))
        p.drawText(line, Qt.AlignLeft | Qt.AlignVCenter,
                   QFontMetrics(bold).elidedText(self.text(), Qt.ElideMiddle, int(room)))
        if self.hasFocus():
            p.setPen(QPen(QColor(T.ACCENT), 1))
            p.drawRect(area.adjusted(0.5, 0.5, -1.5, -1.5))


class DropArea(QFrame):
    """The large area in the middle. A dropped photo opens the folder it is in."""
    folderDropped = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("DropArea")
        self.setAcceptDrops(True)
        self.setFixedHeight(280)
        self._over = False
        column = QVBoxLayout(self)
        column.setContentsMargins(24, 24, 24, 24)
        column.setSpacing(8)
        title, line = QLabel("Open a shoot folder"), QLabel("Drop a folder of RAW, TIFF or JPEG photos here")
        title.setObjectName("StartTitle")
        line.setObjectName("StartLine")
        self.button = AnimatedButton("Choose folder", variant="primary", trailing=None)
        self.button.setObjectName("PrimaryButton")
        self.button.setCursor(Qt.PointingHandCursor)
        column.addStretch(1)
        for label in (title, line):
            label.setAlignment(Qt.AlignCenter)
            label.setAttribute(Qt.WA_TransparentForMouseEvents)
            column.addWidget(label)
        column.addSpacing(14)
        column.addWidget(self.button, 0, Qt.AlignHCenter)
        column.addStretch(1)

    def dragEnterEvent(self, event):
        self._over = FolderCard._dropped_folder(event.mimeData()) is not None
        event.acceptProposedAction() if self._over else event.ignore()
        self.update()

    def dragLeaveEvent(self, _event):
        self._over = False
        self.update()

    def dropEvent(self, event):
        folder = FolderCard._dropped_folder(event.mimeData())
        self._over = False
        self.update()
        if folder is not None:
            event.acceptProposedAction()
            self.folderDropped.emit(str(folder))

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setPen(QPen(QColor(T.ACCENT if self._over else T.BORDER), 1, Qt.SolidLine if self._over else Qt.DashLine))
        p.setBrush(QColor(T.HOVER if self._over else T.PANEL))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), T.RADIUS, T.RADIUS)


class StartPage(QWidget):
    folderChosen = Signal(str)          # dropped, or a recent shoot was clicked

    def __init__(self):
        super().__init__()
        self.setObjectName("StartPage")
        middle = QWidget()
        column = QVBoxLayout(middle)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        self.drop = DropArea()
        self.drop.folderDropped.connect(self.folderChosen)
        column.addWidget(self.drop)
        self.recent = QWidget()
        self._rows = QVBoxLayout(self.recent)
        self._rows.setContentsMargins(0, 24, 0, 0)
        self._rows.setSpacing(0)
        heading = QLabel("Recent shoots")
        heading.setObjectName("SectionTitle")
        self._rows.addWidget(heading)
        self._rows.addSpacing(6)
        self.recent.setVisible(False)
        column.addWidget(self.recent)
        self.rows = []
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 16, 24, 16)
        outer.addStretch(1)
        outer.addWidget(middle)
        outer.addStretch(1)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        side = max(24, (self.width() - 640) // 2)
        self.layout().setContentsMargins(side, 16, side, 16)

    def show_shoots(self, shoots):
        for row in self.rows:
            row.deleteLater()
        self.rows = []
        for shoot in shoots:
            row = RecentRow(shoot)
            row.clicked.connect(lambda _on=False, folder=str(shoot.folder): self.folderChosen.emit(folder))
            self._rows.addWidget(row)
            self.rows.append(row)
        self.recent.setVisible(bool(shoots))

    def show_picture(self, shoot, image):
        for row in self.rows:
            if row.shoot == shoot:
                row.set_picture(image)


