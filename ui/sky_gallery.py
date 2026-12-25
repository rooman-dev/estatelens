"""Thumbnail selectors for the batch settings and the selected photo."""

from functools import lru_cache

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import QListWidget, QListWidgetItem

from processing import sky_presets


@lru_cache(maxsize=max(8, len(sky_presets.PRESETS)))
def thumbnail(path):
    rgb = sky_presets.load(path)
    h, w = rgb.shape[:2]
    image = QImage(rgb.data, w, h, 3*w, QImage.Format_RGB888)
    return image.scaled(160, 160, Qt.KeepAspectRatio, Qt.SmoothTransformation).copy()


class SkyGallery(QListWidget):
    def __init__(self, batch=False):
        super().__init__()
        self.setAccessibleName("Default batch sky" if batch else "Preview sky presets")
        self.setViewMode(QListWidget.IconMode)
        self.setMovement(QListWidget.Static)
        self.setIconSize(QSize(118, 66))
        self.setGridSize(QSize(130, 92))
        self.setWrapping(batch)
        self.setFixedHeight(196 if batch else 114)
        self.setHorizontalScrollMode(QListWidget.ScrollPerPixel)
        self.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        for path in sky_presets.PRESETS:
            try:
                icon = QIcon(QPixmap.fromImage(thumbnail(path)))
            except ValueError:
                continue
            item = QListWidgetItem(icon, sky_presets.name(path))
            item.setData(Qt.UserRole, path)
            item.setToolTip(f"{item.text()} · {sky_presets.type_of(path)}")
            self.addItem(item)
        self.select_path(sky_presets.DEFAULT)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.isWrapping():                       # two beside each other, whatever the panel's width
            cell = min(130, (self.viewport().width() - 2) // 2)
            self.setGridSize(QSize(cell, 92))
            self.setIconSize(QSize(cell - 12, 66))

    def select_path(self, path):
        for i in range(self.count()):
            if self.item(i).data(Qt.UserRole) == path:
                self.setCurrentRow(i)
                return

    def only(self, kind):
        """Offer only skies of this type; None offers all."""
        for i in range(self.count()):
            item = self.item(i)
            allowed = kind is None or sky_presets.type_of(item.data(Qt.UserRole)) == kind
            flags = Qt.ItemIsSelectable | Qt.ItemIsEnabled
            item.setFlags(item.flags() | flags if allowed else item.flags() & ~flags)

    def path(self):
        item = self.currentItem()
        return item.data(Qt.UserRole) if item is not None else None
