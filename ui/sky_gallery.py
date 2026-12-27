"""The skies to choose from: the eleven presets and the user's own sky photos, in one grid."""

from functools import lru_cache
from pathlib import Path

import cv2
from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QStyle, QStyledItemDelegate

from core.image_io import imread_any
from processing import sky_presets
from ui.step_previews import downscale, to_qimage
from ui.style import T

COLUMNS, TILE_HEIGHT, GAP = 4, 48, 4


@lru_cache(maxsize=max(8, len(sky_presets.PRESETS)))
def thumbnail(path):
    return to_qimage(downscale(sky_presets.load(path), 160))


def own_thumbnail(path):
    """Like thumbnail(), for a photo that is not a preset. ValueError if it can't be read."""
    bgr = imread_any(path, cv2.IMREAD_REDUCED_COLOR_4)
    if bgr is None:
        raise ValueError(f"Cannot read {Path(path).name}")
    return to_qimage(downscale(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 160))


class _Tile(QStyledItemDelegate):
    def sizeHint(self, _option, _index):
        return self.parent().gridSize()

    def paint(self, p, option, index):
        tile = QRectF(option.rect).adjusted(GAP / 2, GAP / 2, -GAP / 2, -GAP / 2)
        pixmap = index.data(Qt.DecorationRole)
        scale = max(tile.width() / pixmap.width(), tile.height() / pixmap.height())
        part = QRectF(0, 0, tile.width() / scale, tile.height() / scale)
        part.moveCenter(QRectF(pixmap.rect()).center())
        chosen, over = option.state & QStyle.State_Selected, option.state & QStyle.State_MouseOver
        p.save()
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        if not option.state & QStyle.State_Enabled:
            p.setOpacity(0.45)
        shape = QPainterPath()
        shape.addRoundedRect(tile.adjusted(2, 2, -2, -2) if chosen else tile, 5, 5)
        p.setClipPath(shape)
        p.drawPixmap(tile, pixmap, part)
        p.setClipping(False)
        if chosen or over:
            p.setPen(QPen(QColor(T.ACCENT), 2 if chosen else 1))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(tile.adjusted(-0.5, -0.5, 0.5, 0.5), 6, 6)
        p.restore()


class SkyGallery(QListWidget):
    """A grid that is always as tall as its skies, so nothing scrolls inside the panel."""

    def __init__(self):
        super().__init__()
        self.setAccessibleName("Sky for the next run")
        self.setViewMode(QListWidget.IconMode)
        self.setMovement(QListWidget.Static)
        self.setResizeMode(QListWidget.Adjust)
        self.setSpacing(0)
        self.setMouseTracking(True)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setItemDelegate(_Tile(self))
        for path in sky_presets.PRESETS:
            try:
                self._add_tile(path, thumbnail(path))
            except ValueError:
                continue
        self._fit()
        self.select_path(sky_presets.DEFAULT)

    def _add_tile(self, path, image):
        item = QListWidgetItem()
        item.setData(Qt.DecorationRole, QPixmap.fromImage(image))
        item.setData(Qt.UserRole, path)
        item.setData(Qt.AccessibleTextRole, sky_presets.name(path))
        item.setToolTip(f"{sky_presets.name(path)} · {sky_presets.type_of(path)}")
        self.addItem(item)

    def add(self, path):
        """Put the user's own sky photo in the grid, once, and choose it. ValueError if it can't be read."""
        path = Path(path)
        if not self.select_path(path):
            self._add_tile(path, own_thumbnail(path))
            self._fit()
            self.select_path(path)

    def _fit(self):
        rows = (self.count() + COLUMNS - 1) // COLUMNS
        self.setGridSize(QSize(max(40, (self.width() - 1) // COLUMNS), TILE_HEIGHT + GAP))
        self.setFixedHeight(rows * (TILE_HEIGHT + GAP) + 2)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def wheelEvent(self, event):
        event.ignore()                      # the panel scrolls, not the grid

    def select_path(self, path):
        for i in range(self.count()):
            if self.item(i).data(Qt.UserRole) == path:
                self.setCurrentRow(i)
                return True
        return False

    def path(self):
        item = self.currentItem()
        return item.data(Qt.UserRole) if item is not None else None
