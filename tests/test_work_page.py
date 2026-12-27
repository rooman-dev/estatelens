"""The page with an open shoot: where the parts go, the tools, the menus. Runs without a screen."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
from PySide6.QtCore import QEvent, QMimeData, QPointF, QSize, Qt, QUrl  # noqa: E402
from PySide6.QtGui import QColor, QDropEvent, QFocusEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from core import manual, scheduler  # noqa: E402
from processing import sky_presets  # noqa: E402
from ui.main_window import FuseSettings, FuseWorker, MainWindow  # noqa: E402
from ui.backdrop import PHOTO, Backdrops  # noqa: E402
from ui.sky_gallery import thumbnail  # noqa: E402
from ui.step_previews import to_array, to_qimage  # noqa: E402
from ui.steps import STEPS, Photo, Told  # noqa: E402
from ui.style import T, apply_theme  # noqa: E402
from ui.widgets import MODULES, BracketDelegate  # noqa: E402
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
            self.w.pages.setCurrentWidget(self.w.work)       # as when the scan is done
        self.w.show()

    def size(self, width, height):
        self.w.resize(width, height)
        app.processEvents()

    def test_nothing_overlaps_or_is_cut_off(self):
        """1440x900 and 1366x700, less the title bar and the window's edges."""
        w, page = self.w, self.w.work
        for width, height in ((1440, 868), (1366, 700), (1360, 664), (1140, 640)):
            self.size(width, height)
            for button in page.tools.buttons:
                self.assertTrue(page.tools.rect().contains(button.geometry()), (height, button.text()))
                self.assertGreaterEqual(button.height(), 38)                # its icon and name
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
        self.assertEqual([a.text() for a in actions], [*(s.name for s in STEPS), "", "Room Light (AI)"])   # "": the line
        actions[6].trigger()
        self.assertEqual(w._step, "sky")
        w._busy = True
        w.close_shoot()                                                             # not during a run
        self.assertIn(w.pages.currentWidget(), (w.scan_page, w.work))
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

    def test_the_sky_grid_never_scrolls_and_takes_own_skies(self):
        w = self.w
        w.pick_step("sky")
        for size in ((1440, 868), (1360, 664)):
            self.size(*size)
            grid = w.sky_gallery
            last = grid.visualItemRect(grid.item(grid.count() - 1))
            self.assertTrue(grid.viewport().rect().contains(last))
            self.assertEqual(len({grid.visualItemRect(grid.item(i)).y() for i in range(grid.count())}), 3)   # rows of four
        own = Path(self.folder.name) / "my garden sky.png"
        picture(300, 200, 90).save(str(own))
        with patch("ui.main_window.QFileDialog.getOpenFileName", return_value=(str(own), "")):
            w.choose_sky_button.click()
            w.choose_sky_button.click()                     # the same photo again: still one tile
        app.processEvents()
        self.assertEqual((grid.count(), grid.path(), w.sky_name.text()), (12, own, "my garden sky"))
        self.assertTrue(grid.viewport().rect().contains(grid.visualItemRect(grid.item(11))))
        broken = Path(self.folder.name) / "broken.jpg"
        broken.write_bytes(b"no picture")
        with patch("ui.main_window.QFileDialog.getOpenFileName", return_value=(str(broken), "")):
            w.choose_sky_button.click()
        self.assertEqual((grid.count(), grid.path()), (12, own))
        self.assertIn("can't be read", w.preview_status.text())

    def test_an_own_sky_is_found_again_when_the_shoot_is_reopened(self):
        own = Path(self.folder.name) / "mine.png"
        picture(300, 200, 90).save(str(own))
        frames = [{"path": Path("a.jpg"), "exposure": 1, "f_number": 4, "iso": 100}]
        options = FuseWorker([frames], Path("."), FuseSettings(False, True, True), 1.5, 1.1, sky_path=own).options
        plain = FuseWorker([frames], Path("."), FuseSettings(False, True, True), 1.5, 1.1).options
        self.assertNotIn("sky_file", plain)                 # nothing new is saved for the presets
        saved = SimpleNamespace(settings=options, rows={0: {"output_path": str(own)}})
        self.w.show_saved_settings(saved)
        self.assertEqual(self.w.sky_gallery.path(), own)
        options["sky_file"] = str(own.with_name("gone.png"))
        with patch.object(self.w.toast, "show_message") as said:
            self.w.show_saved_settings(saved)
        self.assertIn("can't be found", said.call_args.args[0])

    def test_reset_is_on_only_when_the_page_differs_from_the_start(self):
        w = self.w
        for step, change in (("merge", lambda: w.half_size.setChecked(True)), ("straighten", lambda: w.straighten.setChecked(False)),
                             ("sky", lambda: w.lighting.setValue(70)), ("sky", lambda: w.sky_gallery.setCurrentRow(0)),
                             ("match", lambda: w.tone_sync.setChecked(True)), ("export", lambda: w.web_export.setChecked(False)),
                             ("colour", lambda: w.brightness.setValue(20)), ("export", lambda: w.web_quality.slider.setValue(70))):
            w.pick_step(step)
            self.assertFalse(w.resets[step].isEnabled(), step)
            change()
            self.assertTrue(w.resets[step].isEnabled(), step)
            w.resets[step].click()
            self.assertFalse(w.resets[step].isEnabled(), step)
        self.assertEqual(w._shoot, manual.defaults())
        self.assertEqual((w.brightness.value(), w.lighting.value(), w.sky_gallery.path()), (0, 40, sky_presets.DEFAULT))
        def having(places, text):
            return {step for step, place in places.items() for b in place.findChildren(QPushButton) if b.text() == text}

        # "Copy to all" is beside Auto and Manual, and every footer has "Run on this photo".
        self.assertEqual(having(w.panel.pages, "Copy to all"), {"straighten", "colour", "export"})
        self.assertEqual(having(w.panel.feet, "Run on this photo"), {step.id for step in STEPS})

    def test_the_progress_shown_is_the_modules_that_really_ended(self):
        self.assertEqual([set(m) for m in MODULES], [set(s.reports) for s in STEPS])
        w = self.w
        for i in range(2):
            w.bracket_items.append(w.add_item(f"Photo {i + 1}  (1/50)", index=i))
        w.brackets = [[{"path": Path("a.jpg")}]] * 2
        w.progress.setMaximum(2)
        w._run_indices = [0, 1]
        w.on_pipeline_run_queued([0, 1])
        w.on_pipeline_started(0)
        self.assertEqual(w.progress._fraction(), 0)
        w.on_bracket_started(0)
        for step in ("memory", "read", "align"):
            w.on_step_changed(0, step, "running", "")
            w.on_step_changed(0, step, "done", "")
        w.on_step_changed(0, "merge", "running", "")
        self.assertEqual(w.status.text(), "Photo 1: merging")
        self.assertAlmostEqual(w.progress._fraction(), 2 / 9 / 2)       # Exposures and Check, of one photo in two
        row = w.list.itemDelegate()._parse(w.list.indexFromItem(w.bracket_items[0]))
        self.assertEqual(BracketDelegate._state(row)[0], "Merging, 3 of 9")
        w.on_pipeline_run_finished()
        self.assertEqual(w.progress._fraction(), 0)

    def test_every_warning_counts_as_needs_a_look_not_only_the_first(self):
        w = self.w
        for i, (text, look) in enumerate((
                ("⚠ full size (tiled, low memory) · a.jpg", False),
                ("⚠ full size (tiled, low memory) · ⚠ 2 of 3 frames may not line up: check for double edges · a.jpg", True),
                ("a.jpg · web ✓ · sky kept: scene unsure", True), ("a.jpg · sky kept: interior · web ✓", False))):
            w.bracket_items.append(w.add_item(f"Photo {i + 1}  (1/50)  — ✓ {text}", index=i))
            w.results[i] = (Path("a"), Path("b"))
            index = w.list.indexFromItem(w.bracket_items[i])
            self.assertEqual(w.list.itemDelegate().wants_a_look(index), look, text)
        self.assertEqual(w.look_count(), 2)

    def test_the_list_marks_the_photo_that_is_followed(self):
        w = self.w
        w.brackets = [[{"path": Path(f"{i}.jpg"), "exposure": 1, "f_number": 4, "iso": 100}] for i in range(3)]
        w.bracket_items = [w.add_item(f"Photo {i + 1}  (1/50)", index=i) for i in range(3)]
        w.list.setCurrentItem(w.bracket_items[0])
        w._run_indices = [0, 1, 2]
        w.on_pipeline_run_queued([0, 1, 2])
        w.on_pipeline_started(1)
        self.assertEqual((w.selected_index(), w._preview_wanted, w._pipeline_focus, w._follow_live), (1, 1, 1, True))
        w.list.setCurrentItem(w.bracket_items[0])               # the user looks at another photo
        self.assertFalse(w._follow_live)
        w.on_pipeline_started(2)
        self.assertEqual((w.selected_index(), w._preview_wanted), (0, 0))
        w.follow_button.click()
        self.assertEqual((w.selected_index(), w._preview_wanted, w._follow_live), (2, 2, True))
        w.on_pipeline_run_finished()

    def test_focus_alone_selects_no_photo(self):
        w = self.w
        w.brackets = [[{"path": Path("a.jpg"), "exposure": 1, "f_number": 4, "iso": 100}]]
        w.bracket_items = [w.add_item("Photo 1  (1/50)", index=0)]
        app.sendEvent(w.list, QFocusEvent(QEvent.FocusIn))
        self.assertIsNone(w.list.currentItem())
        self.assertIsNone(w._slider_target)                     # still the values of the whole shoot
        QTest.keyClick(w.list, Qt.Key_Down)
        self.assertEqual((w.selected_index(), w._slider_target), (0, 0))

    def test_landscape_photos_stand_one_above_the_other(self):
        v = self.w.viewer
        self.size(1440, 868)
        before, after = v.before, v.after
        after.show()
        for width, height, landscape in ((160, 90, True), (90, 160, False), (100, 100, False)):
            before.set_image(picture(width, height))
            after.set_image(picture(width, height))
            first, second = (pane.frame().translated(pane.pos()) for pane in (before, after))
            self.assertEqual(first.bottom() < second.top(), landscape)
            self.assertEqual(first.right() < second.left(), not landscape)
            self.assertTrue(v.rect().contains(second.toRect()))
        for count in (3, 5, 7):                                     # Merge: a row as wide as the result below it
            before.set_frames([(picture(160, 90), "x")] * count)
            after.set_image(picture(160, 90))
            cells = [cell.translated(before.pos()) for cell in before.frame_cells()]
            large = after.frame().translated(after.pos())
            self.assertEqual(len({round(cell.y()) for cell in cells}), 1)
            self.assertLess(cells[0].bottom(), large.top())
            self.assertAlmostEqual(cells[-1].right() - cells[0].left(), large.width(), delta=3)
            self.assertTrue(v.rect().contains(cells[0].toRect()) and v.rect().contains(large.toRect()))
        v.set_view("slide")
        before.set_image(picture(160, 90))
        self.assertTrue(before.isHidden())
        self.assertGreater(after.frame().width(), after.frame().height())
        v.set_view("both")
        after.hide()                                                # Exposures: from top to bottom
        before.set_frames([(picture(160, 90), "x")] * 3)
        self.assertEqual(len({round(cell.x()) for cell in before.frame_cells()}), 1)

    def test_the_sky_and_scene_backgrounds(self):
        w, page = self.w, self.w.work
        self.size(1440, 868)
        w.pick_step("colour")
        self.assertIsNone(page._behind)
        w.pick_step("sky")
        self.assertIsNone(page._behind)                             # no photo with a new sky: the plain ground
        w._preview_wanted = 0
        w.after_pane.set_image(picture(90, 60))
        w.sky_gallery.setCurrentRow(3)
        w.update_backdrop()
        self.assertIsNone(page._behind)                             # chosen, but not in the photo
        skies = sky_presets.PRESETS
        w._skies[0] = skies[1]
        w.update_backdrop()
        self.assertEqual(page._behind[0], str(skies[1]))            # the sky in the finished photo
        w._sky_composite_cache[0] = None, skies[2], 40, "", 0.0
        w._window_sky = skies[4]
        for mode, sky in (("composite", skies[2]), ("window", skies[4]), ("mask", None)):
            w._sky_display_index, w._sky_display_mode = 0, mode
            w.update_backdrop()
            self.assertEqual(page._behind and page._behind[0], sky and str(sky), mode)
        w._sky_display_index = w._sky_display_mode = None
        w.update_backdrop()
        self.assertEqual(page._behind[0], str(skies[1]))            # back to the photo
        page.grab()
        w._skies[0] = Path("gone.jpg")
        w.update_backdrop()
        page.grab()                                                 # its file is gone: plain, no error
        w._preview_wanted = None
        w._thumbs[0], w._preview_wanted = picture(90, 60), 0
        w._step = "scene"
        w.update_backdrop()
        self.assertEqual(page._behind[0], w._thumbs[0].cacheKey())
        page.grab()
        made = len(page._backdrops._made)
        with patch("ui.backdrop.Backdrops._make", side_effect=AssertionError("made twice")):
            page.grab()
        self.assertEqual(len(page._backdrops._made), made)

    def one_photo(self, text):
        w = self.w
        w.brackets = [[{"path": Path("a.jpg")}]] * 2
        w.bracket_items = [w.add_item(text, index=0), w.add_item("Photo 2  (1/50)", index=1)]
        w._pipeline_focus = 0

    def test_a_warning_is_only_on_the_page_it_is_about(self):
        w = self.w
        self.one_photo("Photo 1  (1/50, 1/10)  ⚠ repeated exposure in this bracket  — ⚠ Too much moved in 1 of 3 photos · ⚠ 1 exposure left out: taken with another lens · "
                       "a_fused.jpg · not straightened: couldn't verify · sky kept: mask unsure · web copy failed: Disk (D:) is full.")
        w._quality[0] = {"verdict": "warn", "reasons": ["the middle exposure looks blurred"], "metrics": {}}
        shown = {}
        for step in STEPS:
            w.pick_step(step.id)
            shown[step.id] = w.panel.note.text()
            self.assertEqual(w.panel.note.isHidden(), not shown[step.id])
        self.assertEqual({name for name, text in shown.items() if "Sky kept" in text}, {"scene", "sky", "export"})
        for words, page in (("Repeated exposure", "exposures"), ("left out", "exposures"), ("blur", "check"), ("Too much moved", "merge"),
                            ("couldn't verify", "straighten"), ("Web copy failed", "export")):
            self.assertEqual({name for name, text in shown.items() if words in text}, {page}, words)
        self.assertEqual((shown["colour"], shown["match"]), ("", ""))
        w.bracket_items[0].setText("Photo 1  (1/50)  — ✗ failed: One of the photos can't be read.")
        for step in STEPS:
            w.pick_step(step.id)
            self.assertIn("can't be read", w.panel.note.text(), step.id)

    def test_old_messages_leave_the_status_line_but_not_what_is_going_on(self):
        w = self.w
        self.one_photo("Photo 1  (1/50)")
        w.status.setText("Photo 2 updated in 3.0 s.")
        w.say_not_done("Something can't be done.")
        self.assertEqual((w.toast._text, w.status.text()), ("Something can't be done.", ""))
        for act in (lambda: w.list.setCurrentItem(w.bracket_items[1]), lambda: w.strip.picked.emit("colour")):
            w.status.setText("Photo 2 updated in 3.0 s.")
            act()
            self.assertEqual(w.status.text(), "")
        w._busy = True
        w.status.setText("Photo 1: merging")
        w.strip.picked.emit("sky")
        w.list.setCurrentItem(w.bracket_items[0])
        w.say_not_done("Not now.")
        self.assertEqual(w.status.text(), "Photo 1: merging")
        w._busy = False

    def test_text_on_every_sky_background_is_easy_to_read(self):
        def light(rgb):
            c = np.asarray(rgb, float) / 255
            return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) @ (0.2126, 0.7152, 0.0722)
        grey = light(QColor(T.TEXT_2).getRgb()[:3])
        skies = {path.stem: thumbnail(path) for path in sky_presets.PRESETS}
        for name, image in {**skies, "all white": picture(90, 60, 255)}.items():
            made = to_array(Backdrops().get(name, QSize(1437, 869), lambda image=image: image).toImage())
            self.assertGreaterEqual((grey + 0.05) / (light(made).max() + 0.05), 4.5, name)
            self.assertGreater(made.max(), 15 if name.startswith("11") else 25, name)     # dark, but not simply black
        lamp = np.full((160, 90, 3), 90, np.uint8)                  # Scene: a grey room with a white lamp
        lamp[20:50, 30:60] = 255
        for name, image in {**skies, "all white": picture(90, 60, 255), "lamp": to_qimage(lamp)}.items():
            made = to_array(Backdrops().get(name, QSize(1437, 869), lambda image=image: image, PHOTO).toImage())
            self.assertGreaterEqual((grey + 0.05) / (light(made).max() + 0.05), 4.5, name)
        self.assertGreater(np.median(made), 25)                     # the lamp does not make the rest black

    def test_every_module_shows_its_real_time_or_nothing(self):
        w, clock = self.w, self.w.strip._clock
        w.brackets = [[{"path": Path(f"{i}.jpg"), "exposure": 1, "f_number": 4, "iso": 100}] for i in range(2)]
        w.bracket_items = [w.add_item(f"Photo {i + 1}  (1/50)", index=i) for i in range(2)]
        w._quality[0] = {"verdict": "ok", "reasons": [], "metrics": {}, "secs": 0.4}
        texts = lambda: {name: cell.time_text() for name, cell in w.strip.cells.items() if cell.time_text()}
        w.list.setCurrentItem(w.bracket_items[0])
        self.assertEqual(texts(), {"check": "0.4 s"})               # nothing else was measured yet
        w._run_indices = [0]
        w.on_pipeline_run_queued([0])
        with patch("ui.main_window.time.perf_counter", return_value=100.0):
            w.on_pipeline_started(0)
            w.on_step_changed(0, "align", "running", "")
        with patch("ui.main_window.time.perf_counter", return_value=102.0):
            w.on_step_changed(0, "align", "done", "frames line up")
            w.on_step_changed(0, "merge", "running", "")
        with patch("ui.steps.time.perf_counter", return_value=103.5):
            self.assertEqual(texts(), {"check": "0.4 s", "merge": "3.5 s"})
        self.assertTrue(clock.isActive())
        self.assertEqual(w.strip.cells["merge"].share, 0.5)         # lined up, not merged yet
        w.list.setCurrentItem(w.bracket_items[1])                   # another photo has no clock
        self.assertEqual((texts(), clock.isActive()), ({}, False))
        w.list.setCurrentItem(w.bracket_items[0])
        with patch("ui.main_window.time.perf_counter", return_value=104.0):
            w.on_step_changed(0, "merge", "done", "3 exposures merged")
            w.on_step_changed(0, "tone", "skipped", "off")
        w.on_pipeline_run_finished()
        self.assertEqual(texts(), {"check": "0.4 s", "merge": "4.0 s"})     # Match was off: no time
        self.assertFalse(clock.isActive())

    def test_exposures_and_check_show_the_size_of_the_camera_files(self):
        w = self.w
        w.brackets = [[{"path": Path("a.jpg")}]]
        w._preview_wanted = 0
        w._raw_sizes = {0: (4032, 2268)}
        for step in ("exposures", "check"):
            w._step = step
            w.refresh_readouts()
            self.assertEqual(w.size_label.text(), "4032 × 2268")
        w._preview_cache[0] = (None, None, ((4032, 2268), (3900, 2100)))
        for step, size in (("exposures", "4032 × 2268"), ("check", "4032 × 2268"), ("colour", "3900 × 2100")):
            w._step = step
            w.refresh_readouts()
            self.assertEqual(w.size_label.text(), size)
        w._preview_cache.clear()

    def test_colour_fits_without_scrolling_at_1440x900(self):
        w = self.w
        w._suggestion = (160, 110)
        w.suggestion_label.setText("Your usual for bedrooms and living rooms: contrast 1.6, colour 1.10")
        w.suggestion_box.show()
        w.pick_step("colour")
        photo = Photo(steps=None, earlier=True, sliders=(1.5, 1.1), output="PXL_20261201_071929516.RAW-02.ORIGINAL_fused.jpg")
        w.panel.show_step("colour", Told("done", "", [("File", photo.output, photo.output), ("Time", "0.2 s")]))
        self.size(1440, 868)
        self.assertEqual(w.panel.scroll.verticalScrollBar().maximum(), 0)


if __name__ == "__main__":
    unittest.main()
