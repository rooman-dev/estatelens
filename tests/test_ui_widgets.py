"""The redesigned window: it builds, the switches still behave as checkboxes, and the
bracket-list delegate reads the row text MainWindow writes. Runs without a screen."""

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QMimeData, QPoint, QPointF, QRectF, Qt, QThreadPool, QUrl  # noqa: E402
from PySide6.QtGui import QDropEvent, QStandardItem, QStandardItemModel  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QAbstractButton, QApplication, QCheckBox, QMessageBox, QPushButton, QStyleOptionViewItem  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPixmap  # noqa: E402

from PySide6.QtCore import QEvent, QSize  # noqa: E402
from PySide6.QtGui import QWheelEvent, QFontDatabase, QKeyEvent, QMouseEvent  # noqa: E402

from ui.compare import CompareCanvas, line_up, qimage_to_rgb, rgb_to_qimage  # noqa: E402
from ui.main_window import MainWindow, fit_preview, load_thumbnail  # noqa: E402
from ui.steps import STEPS, Photo, tell  # noqa: E402
from ui.style import T, apply_theme  # noqa: E402
from ui.viewer import ImagePane  # noqa: E402
from ui.widgets import (  # noqa: E402
    PIPELINE_STEPS, STEPS_ROLE, THUMB_ROLE, AnimatedButton, BracketDelegate, FolderCard, ProgressBar, count_photos,
    Slider, AutoSwitch, app_logo, describe_output, draw_icon, icon_pixmap, new_pipeline_record, pipeline_summary, row_warnings,
    update_pipeline_record, window_icon,
)

app = QApplication.instance() or QApplication([])


def parse(text, bracket):
    model = QStandardItemModel()
    item = QStandardItem(text)
    if bracket is not None:
        item.setData(bracket, Qt.UserRole)
    model.appendRow(item)
    return BracketDelegate()._parse(model.index(0, 0))


class BracketRowTests(unittest.TestCase):
    def test_header_states(self):
        ready = parse("Photo 2  (1/50 ISO97, 1/33 ISO667)", 1)
        self.assertEqual((ready["kind"], ready["title"], ready["state"]), ("header", "Photo 2", "ready"))
        self.assertEqual(ready["sub"], "(1/50 ISO97, 1/33 ISO667)")
        self.assertEqual(parse("Photo 2  (1/50 ISO97)  — working…", 1)["state"], "working")
        done = parse("Photo 2  (1/50 ISO97)  — ✓ out_fused.jpg · web ✓", 1)
        self.assertEqual((done["state"], done["detail"]), ("done", "out_fused.jpg · web ✓"))
        failed = parse("Photo 2  (1/50 ISO97)  — ✗ failed: disk full", 1)
        self.assertEqual((failed["state"], failed["detail"]), ("failed", "failed: disk full"))

    def test_warning_precedes_long_filename(self):
        row = parse("Photo 1  (?)  — ⚠ some_long_file.jpg · web copy failed: disk full", 0)
        self.assertTrue(row["detail"].startswith("⚠ web copy failed"))

    def test_a_sky_note_does_not_hide_a_quality_warning(self):
        both = parse("Photo 1  (0 EV)  — ✓ ⚠ 2 of 3 frames may not line up · a.jpg · sky kept: scene unsure", 0)
        lines = [text for text, _colour in BracketDelegate._lines(both)]
        self.assertEqual(len(lines), 2)
        self.assertIn("scene unsure", lines[0])
        self.assertIn("may not line up", lines[1])
        plain = parse("Photo 1  (0 EV)  — ✓ a.jpg", 0)
        self.assertEqual(len(BracketDelegate._lines(plain)), 1)

    def test_reason_for_keeping_an_outdoor_sky_gets_its_own_line(self):
        note = "sky kept: mask unsure around trees (51%)"
        row = parse(f"Photo 4  (1/50 ISO97)  — ✓ long_fused.jpg · level · {note} · web ✓", 3)
        self.assertEqual((row["note"], row["detail"]), (note, "long_fused.jpg · level · web ✓"))
        interior = parse("Photo 1  (1/50 ISO97)  — ✓ long_fused.jpg · sky kept: interior", 0)
        self.assertEqual((interior["note"], interior["detail"]), ("", "long_fused.jpg · sky kept: interior"))

    def test_scene_unsure_is_shown_before_the_file_name(self):
        row = parse("Photo 1  (1/50)  — ✓ long_fused.jpg · level · sky kept: scene unsure · web ✓", 0)
        self.assertEqual((row["note"], row["detail"]), ("sky kept: scene unsure", "long_fused.jpg · level · web ✓"))

    def test_compare_button_stays_on_the_picture(self):
        delegate = BracketDelegate()
        model = QStandardItemModel()
        item = QStandardItem("Photo 1  (1/50)  — ✓ long_fused.jpg")
        item.setData(0, Qt.UserRole)
        model.appendRow(item)
        index, option = model.index(0, 0), QStyleOptionViewItem()
        for room in (150, 300, 500):
            option.rect.setWidth(room)
            cell = delegate._cell(QRectF(QPointF(0, 0), delegate.sizeHint(option, index)))
            button = delegate._compare_rect(cell, delegate._parse(index))
            self.assertTrue(delegate._picture_rect(cell).contains(button))
            self.assertTrue(cell.contains(delegate._picture_rect(cell)))

    def test_the_list_says_in_a_few_words_what_the_panel_says_in_full(self):
        text = ("Photo 1  (1/3873 ISO21, 1/391 ISO21)  — ✓ ⚠ 2 of 3 frames may not line up: check for double edges · "
                "a_fused.jpg · sky kept: scene unsure · web ✓")
        self.assertEqual(BracketDelegate._state(parse(text, 0)), ("Needs a look", T.WARNING))
        self.assertEqual(row_warnings(text), ["2 of 3 frames may not line up: check for double edges",
                                              "sky kept: scene unsure"])
        for fine in ("Photo 1  (0 EV)  — ✓ a.jpg · web ✓",
                     "Photo 1  (0 EV)  — ✓ ⚠ full size (tiled, low memory) · a.jpg"):
            self.assertEqual(BracketDelegate._state(parse(fine, 0)), ("Finished", T.SUCCESS))
            self.assertEqual(row_warnings(fine), [])
        failed = "Photo 2  (0 EV)  — ✗ failed: could not read b.dng (damaged)"
        self.assertEqual(BracketDelegate._state(parse(failed, 1))[0], "Failed")
        self.assertEqual(row_warnings(failed), ["failed: could not read b.dng (damaged)"])

    def test_other_rows(self):
        self.assertEqual(parse("      IMG_0001.CR3", 0), {"kind": "file", "text": "IMG_0001.CR3"})
        self.assertEqual(parse("⚠ no RAW or TIFF files found", None)["kind"], "warning")
        self.assertEqual(parse("Error: folder is gone", None)["kind"], "error")


class FolderCardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name) / "house 1"
        self.folder.mkdir()
        for name in ("a.DNG", "b.dng", "c.jpg", "notes.txt"):
            (self.folder / name).write_bytes(b"")

    def tearDown(self):
        self.tmp.cleanup()

    def drop(self, card, path):
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(path))])
        card.dropEvent(QDropEvent(QPointF(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))

    def test_counts_only_photo_files(self):
        self.assertEqual(count_photos(self.folder, {".dng"}, {".tif"}, {".jpg"}), ("2 RAW · 1 JPEG files", True))
        empty = Path(self.tmp.name) / "empty"
        empty.mkdir()
        self.assertFalse(count_photos(empty, {".dng"}, {".tif"}, {".jpg"})[1])
        self.assertEqual(describe_output(self.folder / "missing")[0], "Created when you press Process")
        self.assertEqual(describe_output(self.folder)[0], "1 JPEG already here")

    def test_card_is_the_path_label_and_a_drop_target(self):
        card = FolderCard("Input folder", "folder", "Choose a shoot folder", "Drop it here")
        self.assertEqual(card.text(), "")
        card.setText(str(self.folder))
        self.assertEqual(card.text(), str(self.folder))
        dropped = []
        card.folderDropped.connect(dropped.append)
        self.drop(card, self.folder)                 # a folder: used as it is
        self.drop(card, self.folder / "a.DNG")       # a file: its folder is used
        self.assertEqual(dropped, [str(self.folder), str(self.folder)])

    def test_open_button_is_not_a_click_on_the_card(self):
        card = FolderCard("Input folder", "folder", "Choose a shoot folder", "Drop it here")
        card.resize(300, card.HEIGHT)
        card.setText(str(self.folder))
        self.assertTrue(card.hitButton(QPoint(40, 40)))
        self.assertFalse(card.hitButton(card._open_rect().center().toPoint()))


class PipelineRecordTests(unittest.TestCase):
    def test_record_follows_reports_and_row_summary(self):
        record = new_pipeline_record(10.0)
        self.assertEqual(set(record["steps"]), {sid for sid, _m, _n in PIPELINE_STEPS})
        update_pipeline_record(record, "memory", "running", "", 10.0)
        update_pipeline_record(record, "memory", "done", "half size", 10.5)
        update_pipeline_record(record, "read", "running", "frame 2 of 3", 11.0)
        self.assertAlmostEqual(record["steps"]["memory"]["secs"], 0.5)
        statuses, text = pipeline_summary(record)
        self.assertEqual(statuses[:3], ("done", "running", "pending"))
        self.assertEqual(text, "Step 2 of 10 · ChromaRaw: Read RAW frames (frame 2 of 3)")
        update_pipeline_record(record, "unknown-step", "done", "", 12.0)   # ignored, no error

    def test_window_shows_a_live_run(self):
        """Feed the window the same signals a FuseWorker sends; the row and the step strip follow."""
        window = MainWindow()
        try:
            window.brackets = [[{}], [{}]]
            window.bracket_items = [window.add_item("Photo 1  (1/50)", index=0),
                                    window.add_item("Photo 2  (1/50)", index=1)]
            window.on_pipeline_run_queued([0, 1])
            window.on_pipeline_started(0)
            cells = window.strip.cells
            self.assertEqual(cells["sky"].told.result, "Not run")
            window.on_step_changed(0, "straighten", "done", "perspective 2.5 deg")
            window.on_step_changed(0, "sky", "running", "looking for real sky")
            statuses, text = window.bracket_items[0].data(STEPS_ROLE)
            self.assertEqual(window._pipeline[0]["steps"]["straighten"]["note"], "straightened 2.5°")
            self.assertEqual(cells["straighten"].told.result, "Turned 2.5°")
            self.assertEqual((cells["sky"].told.status, cells["sky"].told.result), ("running", "Looking for real sky"))
            self.assertEqual(window._step, "sky")                         # walks along with the run
            window.pick_step("merge")
            window.on_step_changed(0, "sky", "done", "kept: interior")
            window.on_step_changed(0, "web", "running", "resizing")
            self.assertEqual(window._step, "merge")                       # until the user picks a step
            self.assertEqual(cells["sky"].told.result, "Indoors, left alone")
            self.assertTrue(cells["sky"].told.dimmed)
            self.assertTrue(text.startswith("Step 8 of 10 · AeroSwap"))
            self.assertIsNone(window.bracket_items[1].data(STEPS_ROLE)[1] or None)   # queued: no step yet
            window.on_pipeline_bracket_done(0, True, "", None, None)
            window.on_pipeline_run_finished()                             # bracket 2 never started
            self.assertNotIn(1, window._pipeline)
            self.assertIsNone(window.bracket_items[1].data(STEPS_ROLE))
        finally:
            window.close()


class StepTests(unittest.TestCase):
    def photo(self, **notes):
        record = new_pipeline_record(0.0)
        for step, (status, note) in notes.items():
            update_pipeline_record(record, step, status, note, 1.0)
        return Photo(frames=[("Dark", "a"), ("Middle", "b"), ("Bright", "c")], quality=("ok", []),
                     steps=record["steps"])

    def test_nine_steps_in_the_real_order_three_words_never_invented(self):
        self.assertEqual([s.name for s in STEPS], ["Exposures", "Check", "Merge", "Straighten", "Colour", "Scene",
                                                   "Sky", "Match", "Export"])
        self.assertEqual([s.name for s in STEPS if s.ai], ["Scene", "Sky"])
        self.assertEqual({r for s in STEPS for r in s.reports}, {sid for sid, _m, _n in PIPELINE_STEPS})
        fresh = Photo(frames=[("Dark", "a")] * 3, quality=("warn", ["a is blurred"]))
        self.assertEqual([tell(s.id, fresh).result for s in STEPS],
                         ["3 exposures", "Warning: a is blurred"] + ["Not run"] * 7)
        self.assertEqual({tell(s.id, None).result for s in STEPS}, {"Not run"})

    def test_results_in_plain_words(self):
        for step, report, status, note, words, look in (
                ("straighten", "straighten", "done", "straightened 1.0°", "Turned 1.0°", "done"),
                ("straighten", "straighten", "done", "already straight", "Already straight", "idle"),
                ("straighten", "straighten", "done", "not straightened: too few lines", "Left alone, too few lines", "idle"),
                ("sky", "sky", "done", "kept: interior", "Indoors, left alone", "idle"),
                ("sky", "sky", "done", "kept: scene unsure", "Left alone, scene unsure", "idle"),
                ("sky", "sky", "done", "sky replaced, original kept as *_nosky.jpg", "Sky replaced", "done"),
                ("match", "tone", "waiting", "runs after the whole shoot", "Waits for the whole shoot", "waiting"),
                ("match", "tone", "skipped", "off", "Off", "idle"),
                ("export", "web", "failed", "disk full", "Failed: disk full", "failed")):
            with self.subTest(step=step, note=note):
                told = tell(step, self.photo(**{report: (status, note)}))
                self.assertEqual((told.result, told.status), (words, look))

    def test_merge_is_not_done_while_only_the_alignment_is(self):
        self.assertEqual(tell("merge", self.photo(align=("done", "frames line up"))).status, "running")

    def test_a_photo_from_an_earlier_session_says_no_preview_saved(self):
        old = Photo(frames=[("Dark", "a")] * 3, quality=("ok", []), earlier=True, scene="Kitchen 97%",
                    sliders=(1.5, 1.1), output="a_fused.jpg", web="a_fused_web.jpg")
        self.assertEqual([tell(s.id, old).result for s in STEPS],
                         ["3 exposures", "Passed", "No preview saved", "No preview saved", "Contrast 1.5, colour 1.10",
                          "Kitchen 97%", "No preview saved", "No preview saved", "Web copy saved"])

    def test_before_is_the_previous_steps_true_output(self):
        window = MainWindow()
        self.addCleanup(window.close)
        frames = [{"path": Path(f"{n}.jpg"), "exposure": t, "f_number": 4, "iso": 100}
                  for n, t in enumerate((0.01, 0.1, 1))]
        window.brackets = [frames]
        window.bracket_items = [window.add_item("Photo 1  (1/50)", index=0)]
        record = window._pipeline[0] = new_pipeline_record(0.0)
        for step, note in (("read", ""), ("align", ""), ("merge", "merged"),
                           ("straighten", "not straightened: too few lines"),
                           ("enhance", "x"), ("scene", "exterior"), ("sky", "sky replaced"), ("web", "saved")):
            update_pipeline_record(record, step, "done", note, 1.0)
        update_pipeline_record(record, "tone", "skipped", "off", 1.0)
        for step, level in (("merge", 10), ("enhance", 60), ("sky", 120), ("web", 180)):
            window.step_previews.put(0, step, np.full((40, 60, 3), level, np.uint8))
        window._pipeline_focus = window._preview_wanted = 0

        def level(pane):
            return None if pane._image is None else round(pane._image.pixelColor(5, 5).red(), -1)
        for step, before, after in (("colour", 10, 60), ("sky", 60, 120),
                                    ("export", 120, 180)):
            window.pick_step(step)
            self.assertEqual((step, level(window.before_pane), level(window.after_pane)), (step, before, after))
        for step, only in (("straighten", 10), ("scene", 60), ("match", 120)):   # nothing to compare: one picture
            window.pick_step(step)
            self.assertEqual((step, level(window.before_pane)), (step, only))
            self.assertTrue(window.after_column.isHidden())
        self.assertEqual(window.before_caption.text(), "Not changed, matching is off")
        window.pick_step("merge")
        self.assertEqual(level(window.after_pane), 10)
        window.step_previews.drop(0, "enhance")            # it ran, but its picture is gone: say so, don't guess
        window.pick_step("colour")
        self.assertEqual(window.after_pane.text(), "No preview saved")

    def test_every_old_control_is_on_its_step(self):
        window = MainWindow()
        self.addCleanup(window.close)
        for step, widgets in {
                "merge": [window.align, window.half_size], "straighten": [window.straighten],
                "colour": [window.contrast, window.saturation, window.suggestion_button],
                "scene": [window.scene_box], "match": [window.tone_sync], "export": [window.web_export],
                "sky": [window.replace_skies, window.lighting, window.sky_gallery,
                        window.sky_button, window.photo_button, window.choose_sky_button, window.save_sky_button]}.items():
            for widget in widgets:
                self.assertTrue(window.panel.pages[step].isAncestorOf(widget), (step, widget))
            window.pick_step(step)
            self.assertEqual(window.panel.scope.isHidden(), step not in ("colour", "export"))
            self.assertEqual([name for name, page in window.panel.pages.items() if not page.isHidden()], [step])


class WindowTests(unittest.TestCase):
    def test_window_builds_with_theme(self):
        apply_theme(app)
        window = MainWindow()
        try:
            # The options are still checkboxes to the rest of the code.
            for toggle in (window.half_size, window.align, window.straighten,
                           window.replace_skies, window.web_export, window.tone_sync):
                self.assertIsInstance(toggle, QCheckBox)
            self.assertFalse(window.half_size.isChecked())
            self.assertFalse(window.tone_sync.isChecked())
            window.tone_sync.setChecked(True)
            self.assertTrue(window.tone_sync.isChecked())
            self.assertFalse(window.process_button.isEnabled())   # nothing to process yet
        finally:
            window.close()

    def test_progress_label_only_after_a_range_is_set(self):
        bar = ProgressBar()
        bar.setFormat("%v / %m photos")
        self.assertEqual(bar.label_text(), "")
        bar.setMaximum(5)
        bar.setValue(2)
        self.assertEqual(bar.label_text(), "2 / 5 photos")


def contrast(a, b):
    """WCAG 2 contrast ratio of two hex colours."""
    def lum(h):
        c = [int(h.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


class ThemeTests(unittest.TestCase):
    def test_text_colours_meet_wcag_aa(self):
        # Every text colour on every ground it is drawn on reaches 4.5:1. TEXT_OFF is only
        # used for disabled controls, which WCAG leaves out.
        pairs = [(T.TEXT, T.PANEL), (T.TEXT_2, T.PANEL), (T.TEXT_3, T.PANEL), (T.TEXT_3, T.APP),
                 (T.TEXT_3, T.RAISED), (T.TEXT_2, T.HOVER), (T.TEXT_2, T.ACCENT_SOFT), (T.TEXT_2, T.SECTION),
                 (T.TEXT, T.CANVAS), (T.TEXT_2, T.CANVAS), (T.TEXT, T.MENU), (T.TEXT_2, T.WELL), (T.ICON, T.PANEL),
                 (T.ACCENT_TEXT, T.PANEL), (T.ACCENT_TEXT, T.ACCENT_SOFT),
                 (T.ACCENT_INK, T.ACCENT), (T.ACCENT_INK, T.ACCENT_PRESSED),
                 (T.NOTE_TEXT, T.NOTE), *((T.ACCENT_INK, colour) for colour in T.AI),
                 *((colour, ground) for colour in (T.SUCCESS, T.WARNING, T.DANGER)
                   for ground in (T.PANEL, T.SECTION, T.ROW_HOVER, T.ACCENT_SOFT))]
        for fg, bg in pairs:
            with self.subTest(fg=fg, bg=bg):
                self.assertGreaterEqual(contrast(fg, bg), 4.5)


class MotionWidgetTests(unittest.TestCase):
    def test_animated_button_is_still_a_push_button(self):
        button = AnimatedButton("Process", variant="primary")
        clicks = []
        button.clicked.connect(lambda: clicks.append(1))
        self.assertIsInstance(button, QPushButton)
        button.click()
        self.assertEqual(clicks, [1])
        # Room for the whole label, so it is never cut to "Proc…".
        self.assertGreaterEqual(button.sizeHint().width(),
                                button.fontMetrics().horizontalAdvance("Process") + 2 * button.PAD["primary"])
        button.setEnabled(False)
        self.assertFalse(button.isEnabled())

    def test_auto_switch_is_a_check_box_and_only_the_other_half_reacts(self):
        switch = AutoSwitch()
        switch.resize(200, 36)
        switch.setChecked(True)
        self.assertIsInstance(switch, QCheckBox)
        self.assertFalse(switch.hitButton(QPoint(40, 18)))        # Auto is on already
        QTest.mouseClick(switch, Qt.LeftButton, Qt.NoModifier, QPoint(160, 18))
        self.assertFalse(switch.isChecked())
        QTest.mouseClick(switch, Qt.LeftButton, Qt.NoModifier, QPoint(40, 18))
        self.assertTrue(switch.isChecked())

    def test_slider_fills_from_its_resting_point(self):
        def white(low, high, value):
            slider = Slider()
            slider.setRange(low, high)
            slider.setValue(value)
            slider.resize(200, 24)
            row = slider.grab().toImage()
            y, ratio = row.height() // 2, row.devicePixelRatio()
            return [x for x in range(4, 196, 8) if row.pixelColor(int(x * ratio), y).lightness() > 200]
        self.assertLess(max(white(0, 100, 50)), 110)              # from the left
        self.assertGreater(min(white(-50, 50, 25)), 90)           # from 0, in the middle
        self.assertLess(max(white(-50, 50, -25)), 110)
        self.assertLess(len(white(-50, 50, 0)), 4)                # only the handle

    def test_progress_bar_value_is_unchanged_by_the_animation(self):
        bar = ProgressBar()
        bar.setMaximum(4)
        bar.setValue(3)
        self.assertEqual(bar.value(), 3)
        bar.setValue(0)                       # a new run starts from empty at once
        self.assertEqual(bar._shown.value, 0.0)

    def test_a_notice_is_visible_after_opening_and_gone_after_its_time(self):
        with patch("ui.motion.motion_enabled", return_value=True):      # the slide-in starts at 0, where it is hidden
            window = MainWindow()
            self.addCleanup(window.close)
            window.show()
            toast = window.toast
            for _opening in range(2):                                   # hidden before each one
                self.assertFalse(toast.isVisible())
                toast.show_message("No sky visible through the window.", "warning", hold_ms=600)
                QTest.qWait(400)
                self.assertTrue(toast.isVisible())
                self.assertGreater(toast._opacity.opacity(), 0.9)
                toast.show_message("Said again before it left", "warning", hold_ms=600)
                QTest.qWait(300)
                self.assertTrue(toast.isVisible())
                deadline = time.time() + 5
                while toast.isVisible() and time.time() < deadline:
                    QTest.qWait(20)
                self.assertFalse(toast.isVisible())

    def test_a_long_notice_wraps_and_a_short_one_stays_on_one_line(self):
        window = MainWindow()
        self.addCleanup(window.close)
        window.resize(1140, 640)                                        # the smallest window
        window.show()
        window.pages.setCurrentWidget(window.work)
        app.processEvents()
        toast = window.toast
        toast.show_message("5 photos processed")
        self.assertEqual(toast.height(), 44)
        toast.show_message("Stopped: Photos can't be saved in the output folder: Windows refused access, or a photo there "
                           "is open in another program. 2 finished, 2 need a look, 10 not processed", "danger")
        needed = toast.fontMetrics().boundingRect(0, 0, toast.width() - 53, 1000, Qt.TextWordWrap, toast._text)
        self.assertGreater(needed.height(), toast.fontMetrics().height() * 1.5)     # more than one line
        self.assertGreaterEqual(toast.height(), needed.height() + 16)
        QTest.qWait(400)
        self.assertTrue(window.pages.rect().contains(toast.geometry()))
        for button in window.pages.findChildren(QAbstractButton):
            if button.isVisible() and not button.visibleRegion().isEmpty():
                place = button.rect().translated(button.mapTo(window.pages, QPoint(0, 0)))
                self.assertFalse(place.intersects(toast.geometry()), button.text())

    def test_a_notice_stands_over_the_middle_of_the_photos(self):
        window = MainWindow()
        self.addCleanup(window.close)
        window.show()
        window.pages.setCurrentWidget(window.work)
        toast = window.toast
        toast.show_message("The output folder can't be the input folder. Choose another one.", "warning")
        QTest.qWait(400)
        for width, height in ((1440, 868), (1366, 700), (1140, 640)):       # it moves along with the window
            window.resize(width, height)
            app.processEvents()
            page, place = window.work, toast.geometry()
            left, right = place.left() - page.photos.geometry().right() - 1, page.panel.x() - place.right() - 1
            self.assertEqual(place.y(), 16)
            self.assertLessEqual(abs(left - right), 1)
            self.assertGreaterEqual(left, 12)

    def test_about_shows_our_icon(self):
        window = MainWindow()
        self.addCleanup(window.close)
        with patch("ui.main_window.QMessageBox.exec"):
            window.show_about()
        box = window.findChild(QMessageBox)
        self.assertEqual(box.icon(), QMessageBox.NoIcon)
        self.assertEqual(box.iconPixmap().deviceIndependentSize().toSize(), QSize(64, 64))
        self.assertIn("EstateLens", box.text())

    def test_run_toast_says_how_the_run_went(self):
        window = MainWindow()
        try:
            window._run_started = None
            window.show_run_toast(5, 0, False)
            self.assertEqual(window.toast._text, "5 photos processed")
            window.show_run_toast(1, 1, False)
            self.assertEqual((window.toast._text, window.toast._kind), ("1 finished, 1 failed", "warning"))
            window.show_run_toast(2, 0, True)
            self.assertEqual(window.toast._kind, "warning")
        finally:
            window.close()


class NowProcessingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_thumbnail_is_small_and_keeps_orientation(self):
        portrait = self.dir / "frame.jpg"
        cv2.imwrite(str(portrait), np.full((2000, 1200, 3), 128, np.uint8))
        image = load_thumbnail(portrait)
        self.assertIsInstance(image, QImage)
        self.assertLessEqual(max(image.width(), image.height()), 720)
        self.assertGreater(image.height(), image.width())

    def test_list_shows_the_middle_exposure(self):
        frames = []
        for n in range(3):
            path = self.dir / f"f{n}.jpg"
            cv2.imwrite(str(path), np.full((60, 80, 3), 40 * (n + 1), np.uint8))
            frames.append({"path": path, "exposure": 0.01 * (n + 1), "f_number": 4, "iso": 100})
        window = MainWindow()
        try:
            window.brackets = [frames]
            window.bracket_items = [window.add_item("Photo 1  (1/50)", index=0)]
            window.on_pipeline_run_queued([0])
            window.on_pipeline_started(0)
            self.assertTrue(window._thumb_pool.waitForDone(5000))          # loads off the GUI thread
            app.processEvents()
            picture = window.bracket_items[0].data(THUMB_ROLE)
            self.assertAlmostEqual(picture.toImage().pixelColor(5, 5).red(), 80, delta=2)      # the middle frame
            self.assertTrue(window.strip.cells["exposures"].live)
            window.on_pipeline_reset()                                     # a new folder: nothing is left over
            self.assertFalse(window.strip.cells["exposures"].live)
        finally:
            window.close()

    def test_process_button_turns_into_stop(self):
        window = MainWindow()
        try:
            window.set_busy(True, processing=True)
            self.assertEqual(window.process_button.text(), "Stop")
            window.set_busy(False)
            self.assertEqual(window.process_button.text(), "Process all")
        finally:
            window.close()


def move_mouse(widget, x, y):
    """A plain hover move, no button held (QTest.mouseMove only moves the cursor)."""
    event = QMouseEvent(QEvent.MouseMove, QPointF(x, y), widget.mapToGlobal(QPointF(x, y)),
                        Qt.NoButton, Qt.NoButton, Qt.NoModifier)
    QApplication.sendEvent(widget, event)


class CompareTests(unittest.TestCase):
    def canvas(self):
        canvas = CompareCanvas()
        canvas.resize(600, 400)
        before = QImage(300, 200, QImage.Format_RGB888)
        before.fill(Qt.black)
        after = QImage(300, 200, QImage.Format_RGB888)
        after.fill(Qt.white)
        canvas.set_images(before, after)
        return canvas

    def test_zoom_cap_tracks_native_pixels_when_resized(self):
        canvas = self.canvas()
        canvas.zoom.reset(((1200, 800),))
        canvas.zoom._factor = 10
        canvas.resize(900, 600)
        self.assertAlmostEqual(canvas.zoom.target(canvas.frame()).width() * canvas.devicePixelRatioF(), 2400)
        canvas.zoom.reset(((60, 40),))
        self.assertAlmostEqual(canvas.frame().width() * canvas.devicePixelRatioF(), 120)
        self.assertEqual(canvas.zoom.percent(canvas), 200)

    def test_divider_follows_the_mouse_without_a_click(self):
        canvas = self.canvas()
        frame = canvas.frame()
        self.assertAlmostEqual(canvas.split(), 0.5)
        move_mouse(canvas, frame.left() + frame.width() * 0.25, frame.center().y())
        self.assertAlmostEqual(canvas.split(), 0.25, places=2)
        move_mouse(canvas, frame.right() + 50, frame.center().y())   # past the edge: clamps
        self.assertEqual(canvas.split(), 1.0)

    def test_before_is_left_of_the_divider_after_is_right(self):
        canvas = self.canvas()
        canvas.set_split(0.5)
        picture = canvas.grab().toImage()
        frame = canvas.frame()
        ratio = picture.devicePixelRatio()
        y = int(frame.center().y() * ratio) + int(40 * ratio)          # below the handle
        left = picture.pixelColor(int((frame.left() + frame.width() * 0.25) * ratio), y)
        right = picture.pixelColor(int((frame.left() + frame.width() * 0.75) * ratio), y)
        self.assertLess(left.lightness(), 30)                          # before (black)
        self.assertGreater(right.lightness(), 225)                     # after (white)

    def test_arrow_keys_move_the_divider(self):
        canvas = self.canvas()

        def settle():                                   # the divider glides there in about 280 ms
            deadline = time.monotonic() + 2
            while canvas._split.running() and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.01)

        QApplication.sendEvent(canvas, QKeyEvent(QEvent.KeyPress, Qt.Key_End, Qt.NoModifier))
        settle()
        self.assertEqual(canvas.split(), 1.0)
        QApplication.sendEvent(canvas, QKeyEvent(QEvent.KeyPress, Qt.Key_Home, Qt.NoModifier))
        settle()
        self.assertEqual(canvas.split(), 0.0)

    def test_compare_button_only_on_finished_rows(self):
        model = QStandardItemModel()
        for text in ("Photo 1  (1/50 ISO97)  — ✓ out_fused.jpg", "Photo 2  (1/50 ISO97)"):
            item = QStandardItem(text)
            item.setData(len(model.findItems("*", Qt.MatchWildcard)), Qt.UserRole)
            model.appendRow(item)
        delegate = BracketDelegate()
        from PySide6.QtCore import QRect
        done = delegate.compare_rect_for(QRect(0, 0, 300, 90), model.index(0, 0))
        ready = delegate.compare_rect_for(QRect(0, 0, 300, 70), model.index(1, 0))
        self.assertFalse(done.isNull())
        self.assertTrue(ready.isNull())

    def test_zoom_loads_native_pair_only_above_fit_and_discards_it(self):
        window = MainWindow()
        self.addCleanup(window.close)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "photo.jpg"
            cv2.imwrite(str(path), np.zeros((1000, 2000, 3), np.uint8))
            small, native = fit_preview(path)
            self.assertEqual(native, (2000, 1000))
            window.results[0] = (path, path)
            window._preview_cache[0] = (small, small, ((2000, 1000), (2000, 1000)))
            window.whole_button.setChecked(True)      # "First and final": the only view with full-size photos
            window.show_preview(0)
            pane = window.before_pane
            self.assertIsNone(pane.zoom.full)
            pos = pane.frame().center() + QPointF(20, 0)
            wheel = QWheelEvent(pos, pos, QPoint(), QPoint(0, 120), Qt.NoButton, Qt.NoModifier,
                                Qt.ScrollUpdate, False)
            QApplication.sendEvent(pane, wheel)
            self.assertGreater(window.after_pane.zoom.factor, 1)
            self.assertLess(window.zoom.offset.x(), 0)
            self.assertTrue(window._detail_pool.waitForDone(5000))
            app.processEvents()
            self.assertEqual([image.width() for image in window.zoom.full], [2000, 2000])
            self.assertEqual(window._preview_cache[0][0].width(), 1200)
            for _ in range(30):
                QApplication.sendEvent(pane, wheel)
            self.assertEqual(max(window.zoom.percent(view) for view in window.zoom.views), 200)
            for view in window.zoom.views:
                self.assertLessEqual(window.zoom.percent(view), 200)
                view.grab()  # exercise the corner labels
            window.open_compare(0)
            self.assertIsNone(window.zoom.full)
            canvas = window._compare.canvas
            QThreadPool.globalInstance().waitForDone(5000)
            app.processEvents()
            self.assertTrue(canvas.has_images())
            self.assertEqual(canvas.zoom.sizes, ((2000, 1000),))
            pos = canvas.frame().center()
            double = QMouseEvent(QEvent.MouseButtonDblClick, pos, pos, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
            QApplication.sendEvent(canvas, double)
            self.assertAlmostEqual(canvas.zoom.target(canvas.frame()).width() * canvas.devicePixelRatioF(), 2000)
            self.assertTrue(window._detail_pool.waitForDone(5000))
            app.processEvents()
            self.assertEqual(canvas.zoom.full[1].width(), 2000)
            self.assertEqual(canvas.zoom.percent(canvas), 100)
            for _ in range(10):
                QApplication.sendEvent(canvas, wheel)
            self.assertEqual(canvas.zoom.percent(canvas), 200)
            canvas.grab()
            QApplication.sendEvent(canvas, double)
            self.assertIsNone(canvas.zoom.full)
            window._compare.close()

    def test_window_opens_and_closes_the_popup(self):
        window = MainWindow()
        try:
            window.open_compare(0)                 # nothing processed yet
            self.assertIsNone(window._compare)
            image = QImage(80, 60, QImage.Format_RGB888)
            image.fill(Qt.gray)
            window.results[0] = (Path("a.dng"), Path("a_fused.jpg"))
            window._preview_cache[0] = (image, image, ((80, 60), (80, 60)))
            window.open_compare(0)
            dialog = window._compare
            self.assertIsNotNone(dialog)
            self.assertFalse(dialog.canvas.has_images())   # "Lining up the two photos…" first
            for _ in range(200):
                QThreadPool.globalInstance().waitForDone(10)
                app.processEvents()
                if dialog.canvas.has_images():
                    break
            self.assertTrue(dialog.canvas.has_images())    # a flat grey photo can't be lined up:
            self.assertFalse(dialog.lined_up())            # both shown whole instead
            self.assertIn("Couldn't line", dialog.hint_label.text())
            self.assertTrue(dialog.isModal())
            QApplication.sendEvent(dialog, QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
            deadline = time.monotonic() + 3            # the popup fades out in about 280 ms
            while window._compare is not None and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.01)
            self.assertIsNone(window._compare)
        finally:
            window.close()


def textured_scene(w=640, h=480, seed=3):
    """A made-up 'room': random boxes, circles and lines, enough corners for SIFT."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 90, np.uint8)
    for _ in range(120):
        colour = [int(c) for c in rng.integers(0, 255, 3)]
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        kind = rng.integers(0, 3)
        if kind == 0:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(10, 80)), y + int(rng.integers(10, 80))), colour, -1)
        elif kind == 1:
            cv2.circle(img, (x, y), int(rng.integers(5, 40)), colour, -1)
        else:
            cv2.line(img, (x, y), (int(rng.integers(0, w)), int(rng.integers(0, h))), colour, 3)
    return img


class LineUpTests(unittest.TestCase):
    def test_recovers_a_rotated_cropped_brighter_result(self):
        before = textured_scene()
        h, w = before.shape[:2]
        # The 'result': rotated 2 degrees, zoomed in 8% (a straighten-and-crop), and brighter.
        warp = cv2.getRotationMatrix2D((w / 2, h / 2), 2.0, 1.08)
        after = cv2.warpAffine(before, warp, (w, h))
        after = np.clip(after.astype(np.int16) + 40, 0, 255).astype(np.uint8)
        lined, agree = line_up(rgb_to_qimage(before), rgb_to_qimage(after))
        self.assertIsNotNone(lined)
        self.assertGreater(agree, 50)
        self.assertEqual((lined.width(), lined.height()), (w, h))
        got = qimage_to_rgb(lined).astype(np.int16) + 40
        inner = (slice(40, h - 40), slice(40, w - 40))
        # Unaligned, the two differ a lot; lined up, almost every pixel matches.
        unaligned = np.abs(before.astype(np.int16) + 40 - after)[inner].mean()
        aligned = np.abs(np.clip(got, 0, 255) - after)[inner].mean()
        self.assertGreater(unaligned, 30)
        self.assertLess(aligned, 6)

    def test_gives_up_on_a_photo_with_nothing_to_match(self):
        flat = np.full((300, 400, 3), 128, np.uint8)
        lined, _ = line_up(rgb_to_qimage(flat), rgb_to_qimage(flat))
        self.assertIsNone(lined)

    def test_gives_up_on_two_different_scenes(self):
        lined, _ = line_up(rgb_to_qimage(textured_scene(seed=1)), rgb_to_qimage(textured_scene(seed=2)))
        self.assertIsNone(lined)

    def test_canvas_never_zooms_the_before_photo(self):
        canvas = CompareCanvas()
        canvas.resize(600, 400)
        before = QImage(200, 200, QImage.Format_RGB888)          # square, unlike the 3:2 result
        before.fill(QColor(20, 20, 20))         # not the canvas black
        after = QImage(300, 200, QImage.Format_RGB888)
        after.fill(Qt.white)
        canvas.set_images(before, after)
        canvas.set_split(1.0)                                    # all before
        picture = canvas.grab().toImage()
        frame = canvas.frame()
        ratio = picture.devicePixelRatio()
        y = int(frame.center().y() * ratio) + int(40 * ratio)
        # Whole and centred: the square leaves bands at the sides instead of being blown up.
        edge = picture.pixelColor(int((frame.left() + 6) * ratio), y)
        middle = picture.pixelColor(int((frame.center().x() - 60) * ratio), y)
        self.assertLess(middle.lightness(), 30)
        self.assertNotEqual(edge.name(), middle.name())


class IconTests(unittest.TestCase):
    def test_an_icon_is_drawn_pixel_for_pixel_at_every_windows_scale(self):
        for scale in (1, 1.25, 1.5, 1.75, 2, 3):
            for x in (10, 10.5, 7.3):                           # an icon centred in a cell often starts at half a pixel
                screen = QPixmap(round(60 * scale), round(60 * scale))
                screen.setDevicePixelRatio(scale)
                screen.fill(QColor("black"))
                p = QPainter(screen)
                p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
                p.translate(2, 3)
                draw_icon(p, x, 5, "module_merge", T.ACCENT, 29)
                p.end()
                size = round(29 * scale)
                icon = QImage(size, size, QImage.Format_RGB32)
                icon.fill(QColor("black"))
                p = QPainter(icon)
                p.drawPixmap(0, 0, icon_pixmap("module_merge", T.ACCENT, size))
                p.end()
                left, top = round((x + 2) * scale), round(8 * scale)
                shown = screen.toImage().convertToFormat(QImage.Format_RGB32).copy(left, top, size, size)
                shown.setDevicePixelRatio(1)
                self.assertEqual(shown, icon, (scale, x))

    def test_the_logo_has_every_size_windows_asks_for(self):
        icon = window_icon()
        for pixels in (16, 20, 24, 32, 40, 48, 64):             # small and large icon at 100, 125, 150 and 200%
            shown = icon.pixmap(QSize(pixels, pixels), 1.0).toImage()
            self.assertEqual(shown, app_logo(pixels).toImage().convertToFormat(shown.format()), pixels)

    def test_the_logo_is_the_same_picture_as_the_icon_file(self):
        assets = Path(__file__).resolve().parents[1] / "ui" / "assets"
        for pixels in (16, 20, 24, 32, 40, 48, 64, 128, 256):
            logo = app_logo(pixels).toImage().convertToFormat(QImage.Format_ARGB32)
            self.assertEqual((logo.width(), logo.height()), (pixels, pixels))
            self.assertGreater(logo.pixelColor(pixels // 2, pixels // 4).lightness(), 200, pixels)      # the white house
            stored = QIcon(str(assets / "estatelens.ico")).pixmap(QSize(pixels, pixels), 1.0).toImage()
            self.assertEqual(logo, stored.convertToFormat(QImage.Format_ARGB32), pixels)

    def test_a_photo_is_scaled_again_on_a_screen_with_another_scale(self):
        pane = ImagePane("x")
        with patch.object(pane, "_redraw") as redraw:
            app.sendEvent(pane, QEvent(QEvent.DevicePixelRatioChange))
        redraw.assert_called_once()


class FontTests(unittest.TestCase):
    def test_outfit_and_the_icons_ship_with_their_licences_and_load(self):
        assets = Path(__file__).resolve().parents[1] / "ui" / "assets"
        self.assertTrue((assets / "fonts" / "Outfit-Variable.ttf").is_file())
        self.assertIn("SIL Open Font License", (assets / "fonts" / "OFL-Outfit.txt").read_text(encoding="utf-8"))
        self.assertIn("MIT License", (assets / "icons" / "MIT-Phosphor.txt").read_text(encoding="utf-8"))
        for file in (assets / "icons").glob("*.svg"):
            picture = icon_pixmap(file.stem, T.ACCENT, 48).toImage()
            self.assertTrue(any(picture.pixelColor(x, y).alpha() for x in range(0, 48, 3) for y in range(0, 48, 3)), file)
        apply_theme(app)
        self.assertIn(T.FONT_FAMILIES[0], QFontDatabase.families())     # the exact name, or Windows shows Tahoma
        self.assertTrue(T.FONT_FAMILIES[0].startswith("Outfit"))


if __name__ == "__main__":
    unittest.main()
