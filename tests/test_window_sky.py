"""Try window sky (processing/window_sky.py and its button): only sky behind glass changes, and only when asked."""

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from core import scheduler
from core.image_io import imwrite_any
from processing import aeroswap, scenesense, sky_presets
from processing import window_sky as W
from ui import main_window

H, WIDTH = 900, 1200
WINDOW = np.s_[200:600, 400:1000]
BAR = np.s_[200:600, 690:710]
CURTAIN = np.s_[200:600, 400:470]


def room(view="sky", lit=True):
    """-> (photo, darkest exposure, where the sky is). A patterned room with a barred window and a curtain."""
    rng = np.random.default_rng(3)
    photo = cv2.resize(rng.integers(90, 190, (45, 60, 3), np.uint8), (WIDTH, H), interpolation=cv2.INTER_NEAREST)
    photo[:150] = rng.integers(220, 230, (150, WIDTH, 1))    # a plain white ceiling, which looks like sky
    dark = photo.astype(np.float32) / 255 * 0.0012
    sky = np.zeros((H, WIDTH), bool)
    leaves = cv2.resize(rng.uniform(0.3, 1.7, (15, 75, 1)), (600, 120), interpolation=cv2.INTER_NEAREST)[:, :, None]
    if lit:
        haze = rng.integers(-2, 3, (400, 600, 1))
        photo[WINDOW], dark[WINDOW] = (196, 198, 204) + haze, (0.30, 0.31, 0.33)
        photo[480:600, 400:1000], dark[480:600, 400:1000] = (70, 90, 50) * leaves, (0.03, 0.05, 0.02) * leaves
        sky[200:480, 400:1000] = True
        if view == "wall":
            photo[200:480, 400:1000], dark[200:480, 400:1000] = (215, 200, 180), (0.36, 0.30, 0.22)
        for part, colour in ((BAR, 60), (CURTAIN, 214)):
            photo[part], dark[part], sky[part] = colour, 0.0003, False
    return photo, dark, sky


def says_sky_everywhere(rgb, model=None):
    return np.ones(rgb.shape[:2], np.float32)               # the worst case: ceilings and curtains too


def try_sky(photo, dark, model=says_sky_everywhere):
    with patch.object(aeroswap, "sky_probability", model), patch.object(W, "line_up", lambda rgb, d: d):
        return W.replace_window_sky(photo, dark)


class WindowSkyTests(unittest.TestCase):
    def test_only_the_sky_behind_the_glass_changes(self):
        photo, dark, sky = room()
        before = photo.copy()

        def upper_part(rgb, model=None):
            prob = says_sky_everywhere(rgb)
            prob[round(0.68 * len(prob)):] = 0               # the model does know trees
            return prob
        result = try_sky(photo, dark, upper_part)
        self.assertTrue(result.applied, result.reason)
        changed = (result.image != photo).any(axis=2)
        near = cv2.dilate(sky.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0     # 7 px
        self.assertEqual(int((changed & ~near).sum()), 0)
        for name, part in (("ceiling", np.s_[:150]), ("bar", np.s_[210:470, 693:707]), ("curtain", np.s_[210:470, 400:463]),
                           ("trees", np.s_[485:600, 480:1000])):
            self.assertFalse(changed[part].any(), name)
        self.assertGreater(changed[sky].mean(), 0.95)
        np.testing.assert_array_equal(photo, before)

    def test_refusals_leave_the_photo_alone(self):
        photo, dark, _sky = room()
        nothing = lambda rgb, model=None: np.zeros(rgb.shape[:2], np.float32)
        self.assertEqual(try_sky(photo, None).reason, W.NO_DARK)
        self.assertEqual(try_sky(photo, dark, nothing).reason, W.NO_SKY)
        self.assertEqual(try_sky(*room("wall")[:2]).reason, W.NO_SKY)          # a sunlit wall outside
        self.assertEqual(try_sky(*room(lit=False)[:2]).reason, W.NO_WINDOW)    # night, or no window

    def test_the_dark_exposure_is_lined_up_or_refused(self):
        photo, dark, _sky = room()
        shifted = np.roll(dark, (6, -9), (0, 1))
        lined_up = W.line_up(photo, shifted)
        self.assertIsNotNone(lined_up)
        inside = np.s_[40:-40, 40:-40]
        both = (lined_up.mean(2) > 0.1)[inside] == (dark.mean(2) > 0.1)[inside]
        self.assertGreater(both.mean(), 0.995)
        self.assertIsNone(W.line_up(photo, np.full_like(dark, 0.001)))

    def test_a_bracket_without_raw_has_no_dark_exposure(self):
        frames = [{"path": Path(f"{i}.jpg"), "lens": None, "exposure": t, "iso": 100, "f_number": 2.0}
                  for i, t in enumerate((0.1, 0.01, 0.001))]
        self.assertIsNone(W.darkest_exposure(frames))


class WindowSkyButtonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for target in (patch.object(scheduler, "DEFAULT_DB", self.root / "jobs.db"),
                       patch.object(scenesense, "DEFAULT_DB", self.root / "jobs.db")):
            target.start()
            self.addCleanup(target.stop)
        stop = patch("ui.main_window.MainWindow.confirm_stop", return_value=True)      # no dialog to wait for
        stop.start()
        self.addCleanup(stop.stop)

    def wait(self, window):
        end = time.monotonic() + 20
        while (window._busy or window._thread or window._post_thread or window._checks_left
               or window._preview_thread or window._sky_thread):
            QTest.qWait(5)
            self.assertLess(time.monotonic(), end)

    def open(self, outdoors):
        from ui.main_window import MainWindow
        shoot = self.root / "shoot"
        shoot.mkdir()
        photo, _dark, _sky = room()
        imwrite_any(shoot / "room.jpg", photo[:, :, ::-1])
        w = MainWindow()
        self.addCleanup(w.close)
        w.show()
        w.set_input(shoot)
        self.wait(w)
        w.straighten.setChecked(False)
        w.web_export.setChecked(False)
        with patch.object(scenesense, "_probabilities", return_value=(outdoors, {"kitchen": 0.0})), \
             patch("ui.main_window.check_bracket", return_value={"verdict": "ok", "reasons": [], "metrics": {}}), \
             patch.object(W, "replace_window_sky", side_effect=AssertionError("must never run by itself")):
            w.process_or_cancel()
            self.wait(w)
        self.assertIn(0, w.results, w.bracket_items[0].text() + w.status.text())
        w.pick_step("sky")
        self.wait(w)
        return w

    def files(self):
        return {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file() and "jobs.db" not in p.name
                and "step_previews" not in p.parts}

    def test_indoors_it_previews_and_only_save_writes_a_file(self):
        w = self.open(outdoors=0.02)
        self.assertTrue(w.window_sky_button.isVisible() and w.window_sky_button.isEnabled())
        self.assertFalse(w.save_sky_button.isEnabled())
        photo, dark, _sky = room()
        before = self.files()
        made = aeroswap.SkyResult(photo[:, ::-1].copy(), True, None, 0.2)
        with patch.object(W, "darkest_exposure", return_value=dark), \
             patch.object(W, "replace_window_sky", return_value=made) as run:
            w.window_sky_button.click()
            self.wait(w)
            self.assertEqual(run.call_args.args[2], sky_presets.DEFAULT)
            self.assertEqual(w._sky_display_mode, "window")
            self.assertEqual(w.after_caption.text(), "Preview, not saved")
            self.assertEqual(self.files(), before)
            self.assertTrue(w.save_sky_button.isEnabled())
            new = self.root / "window.jpg"
            with patch("ui.main_window.QFileDialog.getSaveFileName", return_value=(str(w.results[0][1]), "")):
                w.save_sky_button.click()                    # the finished photo itself is refused
            self.wait(w)
            self.assertEqual(self.files(), before)
            with patch("ui.main_window.QFileDialog.getSaveFileName", return_value=(str(new), "")):
                w.save_sky_button.click()
            self.wait(w)
        after = self.files()
        self.assertEqual(cv2.imread(str(new)).shape, photo.shape)
        after.pop(new)
        self.assertEqual(after, before)
        w.photo_button.click()
        self.assertFalse(w.save_sky_button.isEnabled())

    def test_a_refusal_says_why_and_offers_nothing_to_save(self):
        w = self.open(outdoors=0.02)
        w.window_sky_button.click()                          # a JPEG: there is no dark RAW
        self.wait(w)
        self.assertIn(W.NO_DARK, w.preview_status.text())
        self.assertFalse(w.save_sky_button.isEnabled())

    def test_not_offered_for_an_exterior(self):
        with patch.object(aeroswap, "sky_probability", lambda rgb, model=None: np.zeros(rgb.shape[:2], np.float32)):
            w = self.open(outdoors=0.98)
        self.assertFalse(w.window_sky_button.isVisible())
        w.try_window_sky()
        self.assertIsNone(w._sky_thread)

    def facts(self, w):
        w.refresh_pipeline_view()
        grid = w.panel._grid
        return {grid.itemAtPosition(r, 0).widget().text(): grid.itemAtPosition(r, 1).widget().text()
                for r in range(grid.rowCount()) if grid.itemAtPosition(r, 0)}

    def full_sky(self):
        """Every photo has an easy sky, and a quick stand-in puts the new one in: only the window is tested here."""
        def replace(rgb, exterior, **_options):
            if exterior is not True:
                return aeroswap.SkyResult(None, False, aeroswap.check_safe(None, exterior), None)
            image = rgb.copy()
            image[:len(image) // 2] = (70, 130, 200)
            return aeroswap.SkyResult(image, True, None, 0.5)
        sky = patch.object(aeroswap, "sky_probability", lambda rgb, model=None: np.ones(rgb.shape[:2], np.float32))
        sky.start()
        self.addCleanup(sky.stop)
        return patch.object(aeroswap, "replace_sky", replace)

    def test_a_room_set_to_exterior_keeps_its_photo_and_says_why(self):
        for outdoors in (0.21, 0.02):
            with self.subTest(outdoors=outdoors), self.full_sky():
                self.setUp()
                w = self.open(outdoors)
                label, verdict, before = w._scene_types[0], w._verdicts[0], self.files()
                w.correct_scene(0, "exterior")
                self.wait(w)
                self.assertEqual(self.files(), before)
                self.assertEqual(w.toast._text, main_window.ROOM_NOTICE)
                self.assertTrue(w.window_sky_button.isVisible() and w.window_sky_button.isEnabled())
                self.assertEqual(self.facts(w)["Saved photo"], "Left alone, looks like a room")
                w.preview_sky_selected()                     # by hand it may still be tried
                self.wait(w)
                self.assertEqual(w._sky_display_mode, "composite")
                self.assertTrue(w.preview_status.text().startswith("Preview:") or "Preview:" in w.preview_status.text())
                self.assertEqual(self.facts(w)["Saved photo"], "Left alone, looks like a room")
                self.assertEqual(self.files(), before)
                w.reprocess(0, "sky")                        # nor does a later run give it a new sky
                self.wait(w)
                self.assertFalse(aeroswap.nosky_path(w.results[0][1]).exists())
                w.correct_scene(0, label)
                self.wait(w)
                self.assertEqual(self.files(), before)
                self.assertEqual(w._verdicts[0], verdict)
                self.assertFalse(w.looks_like_room(0))

    def test_a_likely_exterior_set_by_hand_still_gets_its_sky(self):
        with self.full_sky():
            w = self.open(outdoors=0.6)
            output = w.results[0][1]
            before = output.read_bytes()
            self.assertFalse(aeroswap.nosky_path(output).exists())
            w.correct_scene(0, "exterior")
            self.wait(w)
            self.assertEqual(aeroswap.nosky_path(output).read_bytes(), before)
            self.assertNotEqual(output.read_bytes(), before)
            self.assertEqual(self.facts(w)["Saved photo"], "Sky replaced")
            self.assertFalse(w.window_sky_button.isVisible())
            w.correct_scene(0, "other")
            self.wait(w)
            self.assertEqual(output.read_bytes(), before)

    def test_a_refused_sky_takes_the_last_one_off_the_screen(self):
        with self.full_sky():
            w = self.open(outdoors=0.98)
            w.preview_sky_selected()
            self.wait(w)
            self.assertEqual(w._sky_display_mode, "composite")
            other = sky_presets.PRESETS[3]
            w.sky_gallery.select_path(other)
            refused = aeroswap.SkyResult(None, False, "mask is unsure around trees (34% of the sky area)", 0.3)
            with patch.object(aeroswap, "replace_sky", return_value=refused):
                w.preview_sky_selected()
                self.wait(w)
            self.assertIsNone(w._sky_display_mode)
            self.assertFalse(w.save_sky_button.isEnabled())
            self.assertEqual(w.toast._text, "Dramatic Sunset would leave a pale edge around the trees. Try a brighter sky.")
            self.assertIn("34%", w.preview_status.text())            # the details stay in the panel
            self.assertEqual(self.facts(w)["Saved photo"], "Sky replaced")
            self.assertTrue(w.preview_status.text().startswith("Preview:"))

    def test_problems_and_a_saved_version_are_said_in_a_pop_up(self):
        with self.full_sky():
            w = self.open(outdoors=0.98)
            with patch.object(aeroswap, "replace_sky", side_effect=OSError("no")):
                w.preview_sky_selected()
                self.wait(w)
            self.assertTrue(w.toast._text.startswith("The check for sky failed."))
            w.preview_sky_selected()
            self.wait(w)
            with patch("ui.main_window.QFileDialog.getSaveFileName", return_value=(str(w.results[0][1]), "")):
                w.save_sky_selected()
            self.assertTrue(w.toast._text.startswith("Choose a new filename"))
            new = self.root / "version.jpg"
            refused = aeroswap.SkyResult(None, False, "mask is unsure (30% of the sky area)", 0.3)
            with patch("ui.main_window.QFileDialog.getSaveFileName", return_value=(str(new), "")), \
                 patch.object(aeroswap, "replace_sky", return_value=refused), \
                 patch.object(w.toast, "show_message") as said:
                w.save_sky_selected()
                self.wait(w)
            said.assert_called_once()
            self.assertEqual((said.call_args.args[1], said.call_args.kwargs), ("danger", {"hold_ms": 9000}))
            self.assertIn("can't tell exactly where the sky ends", said.call_args.args[0])
            self.assertFalse(new.exists())
            with patch("ui.main_window.QFileDialog.getSaveFileName", return_value=(str(new), "")):
                w.save_sky_selected()
                self.wait(w)
            self.assertEqual((w.toast._text, w.toast._kind), ("Saved version.jpg", "success"))
            broken = self.root / "broken.jpg"
            broken.write_bytes(b"no photo")
            with patch("ui.main_window.QFileDialog.getOpenFileName", return_value=(str(broken), "")):
                w.choose_sky_selected()
            self.assertIn("broken.jpg can't be read", w.toast._text)
            with patch.object(w.toast, "show_message") as said:
                for _zoom_step in range(3):
                    w.on_detail_ready(w.zoom.token, None, "The file is gone.")
            said.assert_called_once()
            w.on_preview_ready(0, None, None, None, "The file is gone.")
            self.assertTrue(w.toast._text.startswith("Preview failed."))


class PlainWordTests(unittest.TestCase):
    def test_no_pop_up_says_mask(self):
        sky = sky_presets.PRESETS[1]
        for reason in ("mask is unsure around trees (51% of the sky area)", "mask is unsure (40% of the sky area)",
                       "almost all sky (95.0%); the mask or framing looks wrong", "No visible sky after edge refinement",
                       "SceneSense is confident this is an interior", "SceneSense is not sure this is outdoors",
                       "too little sky (1.0%)", "sky does not reach the top edge (3% of the top strip)",
                       "sky too dark for a daytime sky (20/100); night or dusk photo", None):
            for text in (main_window.sky_refusal(reason, sky), main_window.sky_refusal(reason, None)):
                self.assertNotIn("mask", text.lower())
                self.assertTrue(text.endswith("."), text)
        self.assertEqual(main_window.sky_refusal("mask is unsure around trees (51%)", sky),
                         "Scattered Cumulus would leave a pale edge around the trees. Try a brighter sky.")
        self.assertEqual(main_window.sky_refusal("mask is unsure (40%)", sky),
                         "The app can't tell exactly where the sky ends in this photo, so it left it alone.")


if __name__ == "__main__":
    unittest.main()
