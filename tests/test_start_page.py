"""The screens before a shoot is open: the start page with recent shoots, and the scan."""

import json
import os
import shutil
import tempfile
import time
import unittest
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QColor, QFontInfo, QImage
from PySide6.QtWidgets import QApplication, QLabel, QPushButton

from core import scheduler
from core.prototype import find_frames
from ui.main_window import MainWindow, ScanWorker
from ui.start_page import SIDE, TEXT_WIDTH, RecentRow, StartPage, recent_shoots, shoot_name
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
        with closing(scheduler.connect(self.db)) as conn, conn:
            conn.execute("UPDATE jobs SET status = 'pending' WHERE bracket_files LIKE '%Four%p0_%'")
        self.assertEqual([RecentRow(s).count for s in recent_shoots(self.db)],
                         ["4 photos, 3 finished", "3 photos, finished", "2 photos, finished"])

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

    def test_only_the_start_page_shows_before_a_folder(self):
        w = self.window()
        self.assertTrue(w.start_page.isVisible())
        for part in (w.list, w.before_pane, w.after_pane, w.panel, w.strip, w.start_page.recent):
            self.assertFalse(part.isVisible())
        self.assertFalse(w.module_menu.isEnabled())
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
        row, = w.start_page.cards
        self.assertTrue(row.isVisible())
        self.assertEqual((row.text(), row.count), ("House", "2 photos, finished"))
        self.assertIsNotNone(row._pixmap)
        with patch.object(w, "scan"):
            row.click()
        self.assertEqual(w.input_dir, folder)
        self.assertFalse(w.start_page.isVisible())
        self.assertTrue(w.scan_page.isVisible())
        self.assertEqual(w.scan_page.title.text(), "Scanning House")
        self.assertEqual((w.scan_page.files.text(), w.scan_page.photos.text()), ("", ""))    # nothing known yet

    def shoot(self, photos=2, level=90):
        folder = self.dir / "House"
        folder.mkdir()
        image = QImage(60, 40, QImage.Format_RGB888)
        image.fill(QColor(level, level, level))
        for n in range(photos * 3):
            image.save(str(folder / f"p{n}.jpg"))
        return folder

    def settle(self, w, until=lambda: False):
        end = time.monotonic() + 30
        while time.monotonic() < end and not until() and (w._thread or w._checks_left or w._thumb_loading):
            app.processEvents()
            time.sleep(0.005)
        app.processEvents()

    def test_the_scan_shows_the_files_read_and_then_the_photos_found(self):
        folder, w = self.shoot(), self.window()
        read, counts = [], []
        show = w.scan_page.show_read
        with patch.object(w.scan_page, "show_count", side_effect=lambda n: counts.append((n, len(read)))):
            w.set_input(folder)
            w._worker.read.connect(lambda n, total: read.append((n, total)))
            self.settle(w)
        self.assertEqual(read, [(n, 6) for n in range(7)])
        self.assertEqual(counts, [(2, 7)])                       # only after the last file
        self.assertEqual(w.scan_page.files.text(), "6 of 6 files read")
        self.assertTrue(w.list.isVisible())                      # and the shoot opens by itself
        self.assertFalse(w.scan_page.isVisible())
        show(1, 1)
        self.assertEqual(w.scan_page.files.text(), "1 of 1 file read")

    def test_the_start_pictures_never_reach_the_text(self):
        page = StartPage()
        self.assertFalse(any(picture.isNull() for picture in page._pictures))
        for size in ((1440, 830), (1366, 630), (1140, 600), (1140, 1100), (3000, 1400)):
            page.resize(*size)
            places = page.places()
            self.assertGreaterEqual(min(place.left() for place in places), SIDE + TEXT_WIDTH + 39)
            self.assertTrue(all(0 <= place.top() and place.bottom() <= size[1] and place.right() < size[0] for place in places))

    def test_frames_show_only_once_their_photo_is_complete(self):
        """Three photos a minute apart: after each file, the scan knows only the photos that can't grow any more."""
        start = datetime(2026, 1, 1)
        frames = [{"path": self.dir / f"{n}_{k}.jpg", "timestamp": start + timedelta(minutes=n, seconds=k), "exposure": 0.01,
                   "f_number": 2, "iso": 100, "bias": None, "lens": None, "damage": None} for n in range(3) for k in range(3)]
        known, worker = [], None

        def read_files(_folder, progress, found):
            for n, frame in enumerate(frames):
                progress(n, 9)
                known.append(len(groups))
                found.append(frame)
            progress(9, 9)
            return found
        groups, worker = [], ScanWorker(self.dir)
        worker.grouped.connect(lambda i, bracket: groups.append((i, bracket)))
        with patch("ui.main_window.find_frames", read_files), patch("ui.main_window.desktop_jobs.lookup", return_value=[]):
            worker.run()
        self.assertEqual(known, [0, 0, 0, 0, 1, 1, 1, 2, 2])            # the last photo only when everything is read
        self.assertEqual(groups, [(0, frames[:3]), (1, frames[3:6])])

    def test_scan_places_stay_empty_until_their_frames_are_read(self):
        w = self.window()
        page = w.scan_page
        page.start("x")
        self.assertEqual(page.found.photos, [None] * 5)
        w.pages.setCurrentWidget(page)
        image = QImage(9, 16, QImage.Format_RGB888)
        image.fill(QColor(255, 0, 0))
        page.resize(1440, 830)
        page.show_found([[image] * 3, None])
        app.processEvents()
        shown = page.found.grab().toImage()
        column = (page.found.width() - 26 * 4) / 5
        self.assertEqual(shown.pixelColor(10, 30).name(), "#ff0000")
        self.assertEqual(shown.pixelColor(round(column + 26 + 10), 30).name(), T.PANEL.lower())

    def test_cancel_ends_the_scan_and_goes_back_to_the_start_page(self):
        folder, w = self.shoot(), self.window()
        w.set_input(folder)
        w.scan_page.cancel.click()
        self.assertFalse(w.scan_page.cancel.isEnabled())
        self.settle(w)
        self.assertTrue(w.start_page.isVisible())
        self.assertEqual((w.input_dir, w.brackets, w.list.count(), w.windowTitle()), (None, [], 0, "EstateLens"))
        w.set_input(folder)                                      # the next scan is not cancelled
        self.settle(w)
        self.assertEqual(len(w.brackets), 2)

    def test_find_frames_returns_the_same_with_and_without_a_callback(self):
        folder = self.shoot()
        (folder / "broken.jpg").write_bytes(b"no picture")
        (folder / "notes.txt").write_text("x")
        seen = []
        plain = find_frames(folder)
        self.assertEqual(plain, find_frames(folder, lambda *n: seen.append(n)))
        self.assertEqual([f["path"].name for f in plain], sorted(f["path"].name for f in plain))
        self.assertEqual((len(plain), sum(bool(f["damage"]) for f in plain)), (7, 1))
        self.assertEqual(seen, [(n, 7) for n in range(8)])

    def test_every_text_uses_outfit(self):
        old = app.font(), app.palette(), app.styleSheet()
        apply_theme(app)
        self.addCleanup(lambda: (app.setFont(old[0]), app.setPalette(old[1]), app.setStyleSheet(old[2])))
        w = self.window()
        for widget in [w.list, w.sky_gallery, *w.strip.cells.values(),
                       *w.findChildren(QLabel), *w.findChildren(QPushButton)]:
            widget.ensurePolished()
            self.assertEqual(QFontInfo(widget.font()).family(), T.FONT_FAMILIES[0], widget.objectName() or widget)


if __name__ == "__main__":
    unittest.main()
