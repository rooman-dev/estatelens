"""The screen before a folder is open: drop area, recent shoots, the nine steps in words."""

import json
import os
import shutil
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QColor, QFontInfo, QImage
from PySide6.QtWidgets import QApplication, QLabel, QPushButton

from core import scheduler
from ui.main_window import MainWindow
from ui.start_page import recent_shoots, shoot_name
from ui.steps import NOT_RUN, STEPS
from ui.style import T, apply_theme

app = QApplication.instance() or QApplication([])


def add_shoot(db, folder, photos, batch):
    folder.mkdir(parents=True, exist_ok=True)
    with closing(scheduler.connect(db)) as conn, conn:
        for n in range(photos):
            files = [str(folder / f"p{n}_{k}.jpg") for k in range(3)]
            conn.execute("INSERT INTO jobs (bracket_files, status, output_path, created_at, settings) "
                         "VALUES (?, 'complete', 'x.jpg', '2026', ?)",
                         (json.dumps(files), json.dumps({"desktop_run": batch, "desktop_folder": str(folder).lower()})))


class RecentShootsTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.db = self.dir / "t.db"

    def test_newest_three_with_real_counts_and_only_folders_that_exist(self):
        for n, name in enumerate(("One", "Two", "Three", "Four", "Gone")):
            add_shoot(self.db, self.dir / name, n + 1, f"2026-0{n + 1}")
        (self.dir / "Gone").rmdir()
        shoots = recent_shoots(self.db)
        self.assertEqual([(s.folder.name, s.photos) for s in shoots], [("Four", 4), ("Three", 3), ("Two", 2)])
        self.assertEqual(shoots[0].picture.name, "p0_1.jpg")          # the middle exposure

    def test_no_database_is_no_shoots_and_makes_no_file(self):
        self.assertEqual(recent_shoots(self.db), [])
        self.assertFalse(self.db.exists())

    def test_a_raw_folder_is_named_after_the_shoot(self):
        self.assertEqual(shoot_name(Path("C:/shoots/house1/raw")), "house1")


class StartScreenTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        guard = patch.object(scheduler, "DEFAULT_DB", self.dir / "t.db")
        guard.start()
        self.addCleanup(guard.stop)

    def window(self):
        w = MainWindow()
        self.addCleanup(w.close)
        w.show()
        w._thumb_pool.waitForDone()
        app.processEvents()
        return w

    def test_only_the_drop_area_and_step_names_show_before_a_folder(self):
        w = self.window()
        self.assertTrue(w.start_page.isVisible())
        for part in (w.list, w.before_pane, w.after_pane, w.panel, w.start_page.recent):
            self.assertFalse(part.isVisible())
        for step in STEPS:
            cell = w.strip.cells[step.id]
            self.assertTrue(cell.intro)
            self.assertIn(step.intro, cell.accessibleName())
            self.assertNotIn(NOT_RUN, cell.toolTip())
        self.assertFalse(w.whole_button.isEnabled())
        self.assertEqual(w.status.text(), "Choose a folder of RAW, TIFF or JPEG photos")

    def test_a_recent_shoot_opens_with_one_click(self):
        folder = self.dir / "House"
        add_shoot(self.dir / "t.db", folder, 2, "2026-01")
        image = QImage(60, 40, QImage.Format_RGB888)
        image.fill(QColor(90, 90, 90))
        for n in range(2):
            for k in range(3):
                image.save(str(folder / f"p{n}_{k}.jpg"))
        w = self.window()
        row, = w.start_page.rows
        self.assertTrue(row.isVisible())
        self.assertEqual((row.text(), row.count), ("House", "2 photos"))
        self.assertIsNotNone(row._pixmap)
        with patch.object(w, "scan"):
            row.click()
        self.assertEqual(w.input_dir, folder)
        self.assertFalse(w.start_page.isVisible())
        self.assertTrue(w.list.isVisible())

    def test_every_text_uses_outfit(self):
        old = app.font(), app.palette(), app.styleSheet()
        apply_theme(app)
        self.addCleanup(lambda: (app.setFont(old[0]), app.setPalette(old[1]), app.setStyleSheet(old[2])))
        w = self.window()
        for widget in [w.list, w.batch_gallery, w.sky_gallery, *w.strip.cells.values(),
                       *w.findChildren(QLabel), *w.findChildren(QPushButton)]:
            widget.ensurePolished()
            self.assertEqual(QFontInfo(widget.font()).family(), T.FONT_FAMILIES[0], widget.objectName() or widget)


if __name__ == "__main__":
    unittest.main()
