"""Folders with Urdu names, the app's own outputs as input, and the slider, Process and close fixes."""

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QApplication

from core import echolearn
from core.image_io import imread_any, imwrite_any
from core.memory_guard import choose_tile_size
from core.prototype import enhance_and_save, find_frames, fuse_to_image, group_brackets
from processing import aeroswap, tonesync
from processing.sky_replace import read_rgb
from ui.main_window import FuseWorker, MainWindow, finish_output, load_before_image, load_thumbnail

app = QApplication.instance() or QApplication([])
URDU = "گھر کی تصاویر"


def photo(level=1.0, seed=0):
    small = np.random.default_rng(seed).integers(40, 160, (12, 18, 3), np.uint8)
    return np.clip(cv2.resize(small, (240, 160), interpolation=cv2.INTER_CUBIC) * level, 0, 255).astype(np.uint8)


class UrduPathTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name) / URDU
        self.dir.mkdir()

    def test_helpers_match_opencv_and_report_failure(self):
        image, options = photo(), [cv2.IMWRITE_JPEG_QUALITY, 95]
        path = self.dir / "کمرہ.jpg"
        self.assertTrue(imwrite_any(path, image, options))
        plain = self.dir.parent / "plain.jpg"
        cv2.imwrite(str(plain), image, options)
        self.assertEqual(path.read_bytes(), plain.read_bytes())
        np.testing.assert_array_equal(imread_any(path), cv2.imread(str(plain)))
        (self.dir / "empty.jpg").write_bytes(b"")
        self.assertIsNone(imread_any(self.dir / "empty.jpg"))
        self.assertIsNone(imread_any(self.dir / "missing.jpg"))
        self.assertFalse(imwrite_any(self.dir / "no folder" / "a.jpg", image))

    def test_whole_pipeline_in_an_urdu_folder(self):
        for n, level in enumerate((0.5, 1.0, 1.5)):
            self.assertTrue(imwrite_any(self.dir / f"f{n}.jpg", photo(level)))
        (bracket,), _warnings = group_brackets(find_frames(self.dir))
        self.assertEqual(choose_tile_size(bracket, False, available_mb=100_000), 0)
        out = self.dir / "fused" / "f0_fused.jpg"
        out.parent.mkdir()
        image, _note = fuse_to_image(bracket, False, True)
        note, _final = finish_output(enhance_and_save(image, out), out, bracket[1]["path"], True, True)
        self.assertNotIn("failed", note)
        self.assertTrue((out.parent / "web" / "f0_fused_web.jpg").exists())
        self.assertEqual(load_before_image(bracket[1]["path"])[1], (240, 160))
        self.assertFalse(load_thumbnail(bracket[1]["path"]).isNull())

    def test_sky_and_tone_steps_in_an_urdu_folder(self):
        house = np.full((200, 300, 3), 90, np.uint8)
        house[:100] = (200, 210, 230)
        prob = np.zeros((200, 300), np.float32)
        prob[:100] = 1
        out = self.dir / "a_fused.jpg"
        imwrite_any(out, house)
        self.assertTrue(aeroswap.sky_step(house, out, True, prob).applied)
        self.assertEqual(read_rgb(aeroswap.nosky_path(out)).shape, (200, 300, 3))
        items = []
        for n, level in enumerate((0.7, 1.0, 1.4)):
            path = self.dir / f"t{n}_fused.jpg"
            imwrite_any(path, photo(level))
            items.append({"name": path.stem, "out_path": path, "source_path": path, "group": "interior"})
        outcome = tonesync.tone_step(items)
        self.assertEqual(outcome["t0_fused"][0], "corrected")
        self.assertTrue(tonesync.untoned_path(items[0]["out_path"]).exists())


class WindowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        # Never read or write the real preferences database.
        self.learned = dict(echolearn.GLOBAL_DEFAULTS)
        for name, double in (("get_defaults", lambda _scene: dict(self.learned)), ("log_adjustment", mock.Mock())):
            patch = mock.patch.object(echolearn, name, double)
            patch.start()
            self.addCleanup(patch.stop)
        self.window = MainWindow()
        self.addCleanup(self.window.close)

    def finished_brackets(self, n=2):
        """Pretend `n` brackets were processed, without running anything."""
        w = self.window
        w.show_preview = w.reprocess = mock.Mock()
        w.bracket_items = [w.add_item(f"Bracket {i + 1}  (1/50)", index=i) for i in range(n)]
        for i in range(n):
            w._scene_types[i] = "kitchen"
            w.on_bracket_done(i, True, "out.jpg", Path("a.jpg"), Path("out.jpg"))
        return w

    # --- own outputs and input == output ---
    def test_scan_skips_the_apps_own_outputs(self):
        for name in ("a.jpg", "b_FUSED.jpg", "a_fused.jpg", "a_fused_web.jpg", "a_fused_nosky.jpg",
                     "a_fused_untoned.JPG", "fused_room.jpg"):
            imwrite_any(self.dir / name, photo())
        self.assertEqual([f["path"].name for f in find_frames(self.dir)], ["a.jpg", "fused_room.jpg"])

    def test_output_folder_cannot_be_the_input_folder(self):
        w = self.window
        w.input_dir, w.output_dir = self.dir, self.dir / "fused"
        for same in (str(self.dir), str(self.dir).upper(), str(self.dir / "x" / "..")):
            with self.subTest(same=same):
                w.use_output_folder(same)
                self.assertEqual(w.output_dir, self.dir / "fused")
                self.assertIn("can't be the input folder", w.toast._text)
                self.assertEqual(w.status.text(), "")
        w.use_output_folder(str(self.dir / "other"))
        self.assertEqual(w.output_dir, self.dir / "other")

    # --- sliders ---
    def test_selecting_a_bracket_keeps_the_batch_values(self):
        self.window.contrast.setValue(220)
        w = self.finished_brackets()
        w.list.setCurrentItem(w.bracket_items[0])
        w.contrast.setValue(180)
        self.assertEqual(w.post_settings(0)[0], 1.8)
        w.list.setCurrentItem(w.bracket_items[1])
        self.assertEqual(w.contrast.value(), 220)          # its own value, not bracket 1's
        self.assertEqual(w.post_settings()[0], 2.2)        # what Process uses
        w.edit_all_button.click()
        self.assertIsNone(w._slider_target)
        w.contrast.setValue(200)
        self.assertEqual((w.post_settings()[0], w.post_settings(0)[0], w.post_settings(1)[0]), (2.0, 1.8, 2.2))

    def test_slider_move_belongs_to_the_bracket_it_was_made_on(self):
        w = self.finished_brackets()
        w.list.setCurrentItem(w.bracket_items[0])
        w.contrast.setValue(250)
        w.list.setCurrentItem(w.bracket_items[1])          # before the settle timer fires
        w._post_timer.stop()
        w.reprocess_selected()
        w.reprocess.assert_called_with(0)
        self.assertEqual(w._post_queue, [])

    def test_remaking_one_bracket_does_not_replace_the_photo_on_screen(self):
        w = self.finished_brackets()
        w.list.setCurrentItem(w.bracket_items[1])
        w.show_preview.reset_mock()
        w._refusing_one = True
        w.on_bracket_done(0, True, "out.jpg", Path("a.jpg"), Path("out.jpg"))
        w.show_preview.assert_not_called()
        w.on_bracket_done(1, True, "out.jpg", Path("a.jpg"), Path("out.jpg"))
        w.show_preview.assert_called_once_with(1)

    def test_echolearn_suggests_and_apply_sets_only_that_bracket(self):
        self.learned = {"clahe_clip": 1.83, "saturation": 1.21}
        w = self.finished_brackets()
        w.list.setCurrentItem(w.bracket_items[0])
        self.assertEqual(w.contrast.value(), 150)          # suggested, not applied
        self.assertIn("kitchens: contrast 1.8, colour 1.20", w.suggestion_label.text())
        self.assertTrue(w.suggestion_button.isEnabled())
        w.suggestion_button.click()
        self.assertEqual(w.post_settings(0), (1.8, 1.2))
        self.assertEqual(w.post_settings(1), (1.5, 1.1))
        self.assertEqual(w.post_settings(), (1.5, 1.1))
        self.assertFalse(w.suggestion_button.isEnabled())
        echolearn.log_adjustment.assert_not_called()

    def test_no_suggestion_until_something_is_learned(self):
        w = self.finished_brackets()
        w.list.setCurrentItem(w.bracket_items[0])
        self.assertTrue(w.suggestion_box.isHidden())

    # --- Process and closing ---
    def test_second_click_of_a_double_click_does_not_cancel(self):
        w = self.window
        w._busy, w._worker = True, mock.Mock()
        w._ignore_clicks_until = time.perf_counter() + 60
        w.process_or_cancel()
        w._worker.cancel.assert_not_called()
        w._ignore_clicks_until = 0.0
        w.process_or_cancel()
        w._worker.cancel.assert_called_once()
        w._busy, w._worker = False, None

    def test_closing_during_a_run_asks_first(self):
        w = self.window
        w._busy, w._worker = True, mock.Mock(spec=FuseWorker)
        for answer in (False, True):
            with self.subTest(answer=answer), mock.patch.object(w, "confirm_stop", return_value=answer) as ask:
                event = QCloseEvent()
                w.closeEvent(event)
                ask.assert_called_once()
                self.assertFalse(event.isAccepted())       # "yes" closes when the current bracket ends
                self.assertEqual(w._worker.cancel.called, answer)
                self.assertEqual(w._close_pending, answer)
        w._busy, w._worker, w._close_pending = False, None, False


if __name__ == "__main__":
    unittest.main()
