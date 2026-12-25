"""The page with an open shoot: where the parts go, the tools, the menus. Runs without a screen."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl  # noqa: E402
from PySide6.QtGui import QDropEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from core import scheduler  # noqa: E402
from ui.main_window import MainWindow  # noqa: E402
from ui.step_previews import to_qimage  # noqa: E402
from ui.steps import STEPS  # noqa: E402
from ui.style import apply_theme  # noqa: E402
from ui.work_page import Histogram  # noqa: E402

app = QApplication.instance() or QApplication([])


def picture(width, height, level=120):
    return to_qimage(np.full((height, width, 3), level, np.uint8))


class WorkPageTests(unittest.TestCase):
    def setUp(self):
        apply_theme(app)
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        guard = patch.object(scheduler, "DEFAULT_DB", Path(self.folder.name) / "t.db")
        guard.start()
        self.addCleanup(guard.stop)
        self.w = MainWindow()
        self.addCleanup(self.w.close)
        with patch.object(self.w, "scan"):
            self.w.set_input(Path(self.folder.name))
        self.w.show()

    def size(self, width, height):
        self.w.resize(width, height)
        app.processEvents()

    def test_nothing_overlaps_or_is_cut_off(self):
        """1440x900 and 1366x700, less the title bar and the window's edges."""
        w, page = self.w, self.w.work
        for width, height in ((1440, 868), (1360, 664)):
            self.size(width, height)
            for part in (page.tools, page.photos, page.bar, page.panel, page.stat):
                self.assertTrue(page.rect().contains(part.geometry()), (width, part))
            self.assertLess(page.tools.geometry().bottom(), page.bar.y())
            self.assertLess(page.photos.geometry().bottom(), page.bar.y())
            self.assertLess(page.bar.geometry().right(), page.panel.x())
            self.assertGreaterEqual(page.viewer.x() + 14, page.photos.geometry().right())
            for step in STEPS:
                w.pick_step(step.id)
                app.processEvents()
                body = w.panel.scroll.widget()
                self.assertLessEqual(body.width(), w.panel.scroll.viewport().width(), step.id)    # only up and down
                for button in w.panel.findChildren(QPushButton):
                    if button.isVisible():
                        self.assertGreaterEqual(button.width(), button.fontMetrics().horizontalAdvance(button.text()),
                                                (width, button.text()))
                cell = w.strip.cells[step.id]
                self.assertGreater(cell.width(), 60)
            self.assertGreaterEqual(w.process_button.width(), w.process_button.sizeHint().width())

    def test_two_photos_one_photo_with_a_divider_or_only_the_result(self):
        self.size(1440, 868)
        w = self.w
        before, after = w.before_pane, w.after_pane
        before.set_image(picture(300, 500))
        after.set_image(picture(300, 500, 200))
        left, right = before.geometry().translated(0, 0), after.geometry()
        self.assertLess(left.x() + before.frame().right(), right.x() + after.frame().left())
        w.view_buttons["slide"].click()
        self.assertTrue(before.isHidden())
        self.assertIs(after.under, before)
        after.slide_to(after.frame().left() + after.frame().width() * 0.25)
        self.assertAlmostEqual(after._split.value, 0.25, places=2)
        QTest.keyClick(after, Qt.Key_End)
        self.assertEqual(after._split._anim.endValue() if after._split.running() else after._split.value, 1.0)
        w.view_buttons["result"].click()
        self.assertTrue(before.isHidden())
        self.assertIsNone(after.under)
        w.view_buttons["both"].click()
        self.assertFalse(before.isHidden())

    def test_exposures_are_small_beside_a_large_merge(self):
        self.size(1440, 868)
        w = self.w
        w.before_pane.set_frames([(picture(150, 250), name) for name in ("Dark", "Middle", "Bright")])
        w.after_pane.set_image(picture(300, 500))
        cells = w.before_pane.frame_cells()
        self.assertEqual(len({cell.x() for cell in cells}), 1)                    # one above the other
        self.assertLess(cells[0].width() * 2, w.after_pane.frame().width())
        self.assertLessEqual(cells[-1].bottom(), w.before_pane.height())

    def test_zoom_buttons(self):
        self.size(1440, 868)
        w = self.w
        w.before_pane.set_image(picture(300, 500))
        w.after_pane.set_image(picture(300, 500))
        w.zoom.reset(((3000, 5000), (3000, 5000)))
        app.processEvents()
        self.assertFalse(w.move_button.isEnabled())
        w.zoom_in_button.click()
        app.processEvents()
        self.assertAlmostEqual(w.zoom.factor, 1.25)
        self.assertEqual(w.zoom_label.text(), "125% of fit")
        self.assertTrue(w.move_button.isEnabled())
        w.fit_button.click()
        app.processEvents()
        self.assertEqual((w.zoom.factor, w.zoom_label.text()), (1.0, "Fit"))

    def test_histogram_counts_the_picture(self):
        h = Histogram()
        h.show_image(picture(100, 50, 128))
        self.assertEqual([int(row.argmax()) for row in h.levels], [32] * 3)         # 64 bars of 4 levels
        h.show_image(None)
        self.assertIsNone(h.levels)

    def test_a_folder_dropped_anywhere_opens(self):
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(self.folder.name)])
        with patch.object(self.w, "set_input") as opened:
            self.w.dropEvent(QDropEvent(QPointF(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
            opened.assert_called_once()
            self.w.input_button.setEnabled(False)                                   # a run is going on
            self.w.dropEvent(QDropEvent(QPointF(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
            opened.assert_called_once()

    def test_modules_menu_and_close_shoot(self):
        w = self.w
        w.update_menus()
        actions = w.module_menu.actions()
        self.assertEqual([a.text() for a in actions], [s.name for s in STEPS])
        actions[6].trigger()
        self.assertEqual(w._step, "sky")
        w._busy = True
        w.close_shoot()                                                             # not during a run
        self.assertEqual(w.pages.currentIndex(), 1)
        w._busy = False
        w.close_shoot()
        self.assertEqual((w.pages.currentIndex(), w.input_dir, w.windowTitle()), (0, None, "EstateLens"))
        self.assertFalse(w.module_menu.isEnabled())

    def test_hover_card_explains_a_module(self):
        self.size(1440, 868)
        w, tip = self.w, self.w.work.tip
        cell = w.strip.cells["sky"]
        w.strip.hovered.emit(cell)
        tip._appear()
        self.assertTrue(tip.isVisible())
        self.assertLessEqual(tip.geometry().bottom(), w.work.bar.y() + cell.y() + 16)
        w.strip.hovered.emit(None)
        self.assertFalse(tip.isVisible())

    def test_follow_live_can_be_turned_off_and_on(self):
        w = self.w
        w._run_active, w._live_index = True, 0
        w.refresh_pipeline_view()
        self.assertFalse(w.follow_button.isHidden())
        self.assertTrue(w.follow_button.isChecked())
        w.follow_button.click()
        self.assertFalse(w._follow_live)
        with patch.object(w, "show_preview") as shown:
            w.follow_button.click()
        self.assertTrue(w._follow_live)
        shown.assert_called_once_with(0)
        w._run_active, w._live_index = False, None


if __name__ == "__main__":
    unittest.main()
