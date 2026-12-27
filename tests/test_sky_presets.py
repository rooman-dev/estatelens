"""Preset selection, bounded lighting, backups and user scene overrides."""

import os
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from core import scheduler
from core.image_io import existing_extra, imwrite_any
from core.prototype import find_frames
from processing import aeroswap as sky, scenesense, sky_presets as presets, tonesync
from ui.main_window import MainWindow
from ui.sky_gallery import thumbnail
from ui.widgets import SCENE_ROLE


def mask():
    alpha = np.zeros((200, 300), np.float32)
    alpha[:80] = 1
    return alpha


class LibraryTests(unittest.TestCase):
    def test_eleven_skies_keep_their_names_types_and_default(self):
        self.assertEqual([(p.name, presets.type_of(p)) for p in presets.PRESETS],
                         [("01-Clear-Midday.png", "day"), ("02-Scattered-Cumulus.png", "day"),
                          ("03-Golden-Hour.png", "golden"), ("04-Dramatic-Sunset.png", "sunset"),
                          ("05-Blue-Hour.png", "blue-hour"), ("06-Overcast.png", "overcast"),
                          ("07-Morning-Cirrus.png", "day"), ("08-Pastel-Dawn.png", "golden"),
                          ("09-Evening-Glow.png", "blue-hour"), ("10-Starry-Night.png", "blue-hour"),
                          ("11-Dark-Night.png", "blue-hour")])
        self.assertEqual(presets.DEFAULT.name, "07-Morning-Cirrus.png")
        self.assertEqual([p.name[:2] for p in presets.PRESETS if presets.by_hand_only(p)], ["09", "10", "11"])
        self.assertEqual([p.name[:2] for p in presets.PRESETS if presets.night_look(p)], ["10", "11"])
        for own in (None, Path("C:/my skies/10-night.jpg")):         # only the library's own numbers count
            self.assertFalse(presets.by_hand_only(own) or presets.night_look(own))

    def test_the_sky_page_says_the_skies_are_ai_made(self):
        _app = QApplication.instance() or QApplication([])
        window = MainWindow()
        self.addCleanup(window.close)
        said = [label.text() for label in window.findChildren(QLabel)]
        self.assertIn("The eleven library skies are AI-made.", said)


class LightingTests(unittest.TestCase):
    def test_zero_strength_only_swaps_the_sky(self):
        rng = np.random.default_rng(17)
        image = rng.integers(80, 220, (200, 300, 3), np.uint8)
        custom = rng.integers(0, 255, (123, 100, 3), np.uint8)
        for photo in (None, custom):
            result = sky.replace_sky(image, True, photo, mask(), strength=0)
            self.assertTrue(result.applied)
            self.assertGreater(float(cv2.absdiff(result.image, image)[:70].mean()), 10)
            np.testing.assert_array_equal(result.image[result.alpha == 0], image[result.alpha == 0])

    def test_strength_caps_feather_and_evening_warmth(self):
        image = np.full((200, 300, 3), 160, np.uint8)
        blue = np.full_like(image, [10, 30, 160])
        alpha = mask()
        for kind in ("sunset", "blue-hour"):
            delta = sky.lighting_shift(image, alpha, blue, 1, kind)
            self.assertTrue(np.all(np.abs(delta) <= [10, 8, 8]))
            self.assertLess(delta[0], 0)
            self.assertGreater(delta[2], 0)
            np.testing.assert_allclose(sky.lighting_shift(image, alpha, blue, .4, kind), delta * .4)
            lit = sky.match_lighting(image, alpha, blue, 1, kind)
            np.testing.assert_array_equal(lit[:80], image[:80])
            change = cv2.absdiff(lit, image)
            self.assertLess(change[80].mean(), change[150].mean())

    def test_no_lighting_on_skipped_photos_or_night(self):
        dark = np.full((200, 300, 3), 12, np.uint8)
        with patch.object(sky, "match_lighting", side_effect=AssertionError):
            for verdict in (False, None, True):
                result = sky.replace_sky(dark, verdict, prob=mask(), sky_path=presets.DEFAULT)
                self.assertFalse(result.applied)

    def test_cache_sizes_types_and_fit(self):
        self.assertEqual(presets.name(presets.DEFAULT), "Morning Cirrus")
        self.assertEqual([presets.kind(p) for p in presets.PRESETS[:8]],
                         ["day", "day", "golden", "sunset", "blue-hour", "overcast", "day", "golden"])
        for path in presets.PRESETS:
            self.assertIs(presets.load(path), presets.load(path))
            self.assertLessEqual(presets.load(path).shape[1], 2048)
            self.assertLessEqual(max(thumbnail(path).size().toTuple()), 160)
        gradient = np.repeat(np.arange(200, dtype=np.uint8)[:, None, None], 300, axis=1)
        fitted = presets.fit(np.repeat(gradient, 3, axis=2), mask())
        # Same width, no stretching. The brightest band is retained on the horizon side.
        self.assertEqual(int(fitted[79, 0, 0]), 199)
        self.assertEqual(int(fitted[0, 0, 0]), 120)


class LoadingTests(unittest.TestCase):
    def test_own_photos_get_their_type_from_the_file_name(self):
        for name, kind in (("my-blue-hour.jpg", "blue-hour"), ("Blue Hour 2.png", "blue-hour"),
                           ("beach_sunset.jpg", "sunset"), ("holiday.jpg", "day"), ("03-golden.jpg", "golden")):
            self.assertEqual(presets.type_of(Path(name)), kind, name)

    def test_photos_added_to_the_folder_are_offered_and_broken_ones_are_skipped(self):
        import subprocess, sys, shutil
        with tempfile.TemporaryDirectory() as d:
            root = Path(__file__).resolve().parents[1]
            for part in ("processing/sky_presets.py", "core/image_io.py"):
                (Path(d) / part).parent.mkdir(exist_ok=True)
                shutil.copy(root / part, Path(d) / part)
            folder = Path(d) / "assets" / "skies"
            folder.mkdir(parents=True)
            shutil.copytree(root / "ui", Path(d) / "ui", ignore=shutil.ignore_patterns("assets", "__pycache__"))
            imwrite_any(folder / "07-Morning-Cirrus.png", np.full((40, 60, 3), 200, np.uint8))
            imwrite_any(folder / "my-dusk.JPG", np.full((40, 60, 3), 60, np.uint8))
            (folder / "broken.jpg").write_bytes(b"not an image")
            (folder / "notes.txt").write_text("x")
            code = ("from PySide6.QtWidgets import QApplication; a = QApplication([]);"
                    "from ui.sky_gallery import SkyGallery; from processing import sky_presets as p; g = SkyGallery();"
                    "print([g.item(i).toolTip().split(chr(32) + chr(183))[0] for i in range(g.count())], [p.kind(x) for x in p.PRESETS])")
            out = subprocess.run([sys.executable, "-c", code], cwd=d, capture_output=True, text=True, timeout=120)
            self.assertEqual(out.stdout.strip(), "['Morning Cirrus', 'my dusk'] ['day', 'day', 'blue-hour']", out.stderr)

    def test_a_stray_pixel_does_not_move_the_sky(self):
        photo = presets.load(presets.DEFAULT)
        clean, stray = mask(), mask()
        stray[190, 150] = 1
        np.testing.assert_array_equal(presets.fit(photo, clean)[:80], presets.fit(photo, stray)[:80])


class SceneAndBackupTests(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        db = patch.object(scheduler, "DEFAULT_DB", self.root / "jobs.db")
        db.start()
        self.addCleanup(db.stop)

    def wait(self, window):
        end = time.monotonic() + 20
        while window._busy or window._thread or window._checks_left or window._preview_thread or window._sky_thread:
            self.app.processEvents()
            QTest.qWait(5)
            self.assertLess(time.monotonic(), end)

    def test_correct_scene_restores_original_and_reopens_sky_gate(self):
        image = np.full((200, 300, 3), 160, np.uint8)
        imwrite_any(self.root / "house.jpg", image)
        w = MainWindow()
        self.addCleanup(w.close)
        w.show()
        self.assertEqual(w.lighting.value(), 40)
        self.assertEqual(w.sky_gallery.path(), presets.DEFAULT)
        self.assertEqual(w.sky_gallery.count(), len(presets.PRESETS))
        with patch.object(scenesense, "_probabilities", return_value=(.87, {})), \
             patch.object(sky, "sky_probability", return_value=mask()), \
             patch("ui.main_window.check_bracket", return_value={"verdict": "ok", "reasons": [], "metrics": {}}), \
             patch("ui.main_window.echolearn.get_defaults", return_value={"clahe_clip": 2., "saturation": 1.2}) as learned:
            w.set_input(self.root)
            self.wait(w)
            w.straighten.setChecked(False)
            w.web_export.setChecked(False)
            w.process_or_cancel()
            self.wait(w)
            row = w.bracket_items[0]
            self.assertEqual(row.data(SCENE_ROLE), "Exterior 87%")
            output = w.results[0][1]
            backup = sky.nosky_path(output)
            self.assertEqual(backup.parent, output.parent / "extras")
            original = backup.read_bytes()
            self.assertNotEqual(original, output.read_bytes())
            w.photo_menu(w.list.visualItemRect(row).center())            # a right click on the photo
            menu = QApplication.activePopupWidget()
            self.assertIsNotNone(menu)
            rooms = next(a for a in menu.actions() if a.text() == "Correct the scene").menu()
            next(a for a in rooms.actions() if a.text() == "Kitchen").trigger()
            menu.close()
            self.wait(w)
            self.assertEqual(w._scene_types[0], "kitchen")
            self.assertEqual(learned.call_args.args[0], "kitchen")
            self.assertFalse(w.sky_button.isEnabled())
            self.assertEqual(output.read_bytes(), original)
            with closing(scheduler.connect(scheduler.DEFAULT_DB)) as conn:
                result = conn.execute("SELECT label,true_label FROM scene_classifications").fetchone()
                self.assertEqual(tuple(result), ("exterior", "kitchen"))
            w.correct_scene(0, "exterior")
            self.wait(w)
            self.assertTrue(w.sky_button.isEnabled())
            with patch.object(sky, "scene_verdict", return_value=False):
                w.preview_sky_selected()
                self.wait(w)
                self.assertTrue(w._sky_cache[0].applied)
            self.assertEqual(scenesense.saved_correction(output, scheduler.DEFAULT_DB), "exterior")

    def test_night_photo_keeps_its_sky_and_offers_only_blue_hour(self):
        image = np.full((200, 300, 3), 12, np.uint8)
        image[:80] = (90, 45, 40)
        image[120:160, 40:200] = (80, 120, 150)                 # a lit house front
        imwrite_any(self.root / "house.jpg", image)
        w = MainWindow()
        self.addCleanup(w.close)
        w.show()
        blue = next(p for p in presets.PRESETS if presets.kind(p) == "blue-hour")
        with patch.object(scenesense, "_probabilities", return_value=(.87, {})), \
             patch.object(sky, "sky_probability", return_value=mask()), \
             patch("ui.main_window.check_bracket", return_value={"verdict": "ok", "reasons": [], "metrics": {}}):
            w.set_input(self.root)
            self.wait(w)
            w.straighten.setChecked(False)
            w.web_export.setChecked(False)
            w.sky_gallery.select_path(blue)                 # not even a blue-hour batch sky is used by itself
            w.process_or_cancel()
            self.wait(w)
            output = w.results[0][1]
            self.assertFalse(sky.nosky_path(output).exists())
            before = output.read_bytes()
            w.sky_gallery.select_path(presets.DEFAULT)
            w.preview_sky_selected()
            self.wait(w)
            self.assertIn("night or dusk", w.preview_status.text())
            w.preview_sky_selected()
            self.wait(w)
            self.assertNotIn(0, w._sky_composite_cache)
            self.assertIn("only a blue-hour sky", w.preview_status.text())
            w.sky_gallery.select_path(blue)
            self.assertNotIn(0, w._sky_composite_cache)      # choosing a sky is for the next run
            w.preview_sky_selected()
            self.wait(w)
            self.assertEqual(w._sky_composite_cache[0][1], blue)
            self.assertTrue(w.save_sky_button.isEnabled())
            self.assertEqual(output.read_bytes(), before)

    def test_nearly_black_photo_offers_no_sky(self):
        image = np.full((200, 300, 3), 22, np.uint8)
        image[:80] = (45, 30, 28)
        imwrite_any(self.root / "house.jpg", image)
        w = MainWindow()
        self.addCleanup(w.close)
        w.show()
        with patch.object(scenesense, "_probabilities", return_value=(.87, {})), \
             patch.object(sky, "sky_probability", return_value=mask()), \
             patch("ui.main_window.check_bracket", return_value={"verdict": "ok", "reasons": [], "metrics": {}}):
            w.set_input(self.root)
            self.wait(w)
            w.straighten.setChecked(False)
            w.web_export.setChecked(False)
            w.process_or_cancel()
            self.wait(w)
            w.preview_sky_selected()
            self.wait(w)
        self.assertIn("Too dark to replace the sky cleanly", w.preview_status.text())
        self.assertFalse(w.save_sky_button.isEnabled())

    def test_backup_scan_and_legacy_resume_lookup(self):
        output = self.root / "house_fused.jpg"
        output.write_bytes(b"output")
        for make in (sky.nosky_path, tonesync.untoned_path):
            backup = make(output)
            self.assertEqual(backup.parent, self.root / "extras")
            legacy = self.root / backup.name
            legacy.write_bytes(b"legacy")
            self.assertEqual(existing_extra(backup), legacy)
            backup.parent.mkdir(exist_ok=True)
            backup.write_bytes(b"current")
            self.assertEqual(existing_extra(backup), backup)
        self.assertEqual(find_frames(self.root), [])
        self.assertEqual(find_frames(self.root / "extras"), [])
