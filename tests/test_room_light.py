"""Room Light: the light itself on made-up rooms, its files, the depth network and the window."""

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import torch
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from core.image_io import imread_any, imwrite_any
from core.prototype import is_own_output
from models import depth_net
from processing import aeroswap, room_light, sky_blend
from processing.room_light import Bulb, Shape

LAMP = Bulb(x=0.5, y=0.5, near=0.5, strength=2.0, size=0.25, kelvin=6500)


def flat_room(value=60, size=(120, 160)):
    """A grey wall straight ahead: every direction and distance can be worked out by hand."""
    rgb = np.full((*size, 3), value, np.uint8)
    shape = Shape(rgb, np.linspace(0, 1, size[0] * size[1]).reshape(size))
    zero = np.zeros(size, np.float32)
    shape._set(zero, zero, zero, zero + 1)
    return rgb, shape


class LightTests(unittest.TestCase):
    def test_nothing_on_gives_the_same_photo(self):
        rgb = np.random.default_rng(1).integers(0, 256, (90, 70, 3), np.uint8)
        shape = Shape(rgb, np.random.default_rng(2).random((40, 30)))
        for bulbs in ([], [Bulb(strength=0)]):
            result = room_light.relight(rgb, shape, bulbs, 0)
            self.assertTrue(np.array_equal(result, rgb))
            self.assertIsNot(result, rgb)

    def test_the_formula_by_hand(self):
        rgb, shape = flat_room()
        found = room_light.bulb_light(shape, LAMP)
        for row, column in ((60, 80), (10, 20), (100, 150)):
            across, down = 0.5 - (column + 0.5) / 160, (60 - row - 0.5) / 160
            away = room_light.DEEP * 0.5
            r = (across ** 2 + down ** 2 + away ** 2) ** 0.5
            expected = (away / r + 0.3) / 1.3 / (1 + (r / 0.25) ** 2)
            self.assertAlmostEqual(float(found[row, column]), expected, places=4)
        own = sky_blend.to_linear(rgb)[60, 80, 0]
        expected = sky_blend.to_srgb(np.float32([own * (1 + 2 * found[60, 80])]))[0]
        self.assertEqual(room_light.relight(rgb, shape, [LAMP])[60, 80].tolist(), [expected] * 3)

    def test_a_surface_facing_away_gets_nothing(self):
        _rgb, shape = flat_room()
        shape.nz = -shape.nz
        self.assertEqual(float(room_light.bulb_light(shape, LAMP)[60, 80]), 0)

    def test_bulbs_add_up_and_only_three_count(self):
        _rgb, shape = flat_room()
        one = room_light.light(shape, [Bulb(strength=0.2)])[0]
        for count, times in ((3, 3), (5, 3)):
            np.testing.assert_allclose(room_light.light(shape, [Bulb(strength=0.2)] * count)[0], one * times, rtol=1e-4)

    def test_warm_light_is_orange_and_cool_light_keeps_the_colour(self):
        rgb, shape = flat_room()
        r, g, b = (int(v) for v in room_light.relight(rgb, shape, [Bulb(0.5, 0.5, kelvin=2700)])[60, 80])
        self.assertTrue(r > g > b)
        r, g, b = room_light.relight(rgb, shape, [LAMP])[60, 80]
        self.assertTrue(r == g == b)

    def test_total_gain_stays_under_four(self):
        rgb, shape = flat_room(10)
        strong = [Bulb(0.5, 0.5, near=0.05, strength=8, size=0.6, kelvin=6500)] * 3
        self.assertLess(1 + max(one.max() for one in room_light.light(shape, strong)), room_light.MAX_GAIN + 1e-4)
        own, lit = sky_blend.to_linear(rgb), sky_blend.to_linear(room_light.relight(rgb, shape, strong))
        self.assertLessEqual((lit / own).max(), 4.3)                    # 4, and the rounding to whole values
        gains = room_light.limit(np.linspace(0, 20, 2001, dtype=np.float32))
        self.assertTrue((np.diff(gains) >= -1e-6).all())

    def test_nothing_burns_out_and_bright_parts_never_get_darker(self):
        ramp = np.repeat(np.tile(np.arange(256, dtype=np.uint8), (64, 1))[..., None], 3, 2)
        _rgb, shape = flat_room(size=(64, 256))
        lit = room_light.relight(ramp, shape, [Bulb(0.5, 0.5, strength=8, size=0.6, kelvin=5000)] * 3).astype(int)
        self.assertTrue((lit >= ramp).all())
        self.assertLessEqual(lit[ramp < 230].max(), 238)

    def test_darken_room_is_night_look_and_comes_before_the_bulbs(self):
        rgb = np.random.default_rng(3).integers(0, 256, (120, 160, 3), np.uint8)
        _wall, shape = flat_room()
        self.assertTrue(np.array_equal(room_light.relight(rgb, shape, [], 0.8), aeroswap.darken(rgb, 0.8)))
        # A bulb too weak to see: the unrounded way must give what aeroswap.darken gives, to the last level.
        faint = room_light.relight(rgb, shape, [Bulb(strength=1e-6)], 0.8).astype(int)
        self.assertLessEqual(np.abs(faint - aeroswap.darken(rgb, 0.8)).max(), 1)
        self.assertGreater(room_light.relight(rgb, shape, [LAMP], 0.8).mean(), faint.mean())

    def test_the_small_preview_looks_like_the_full_photo(self):
        rgb = cv2.resize(np.random.default_rng(4).integers(40, 200, (6, 8, 3), np.uint8), (640, 480))
        shape = Shape(rgb, cv2.resize(np.float32([[0, 1], [1, 0]]), (80, 60)), edge=320)
        full = room_light.relight(rgb, shape, [Bulb()])
        small = room_light.relight(cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA), shape, [Bulb()])
        self.assertLess(np.abs(cv2.resize(full, (320, 240), interpolation=cv2.INTER_AREA).astype(int) - small).mean(), 1)


class ShapeTests(unittest.TestCase):
    def test_a_floor_faces_up_and_a_wall_faces_the_camera(self):
        depth = np.zeros((200, 200), np.float32)
        depth[100:] = np.linspace(0, 1, 100)[:, None]                   # nearer towards the bottom
        shape = Shape(np.full((200, 200, 3), 128, np.uint8), depth)
        self.assertGreater(shape.nz[40, 100], 0.99)
        self.assertLess(shape.ny[150, 100], -0.3)
        self.assertAlmostEqual(float(shape.nx[150, 100]), 0, places=3)

    def test_depth_is_scaled_between_its_percentiles(self):
        depth = np.tile(np.linspace(5, 9, 300, dtype=np.float32), (200, 1))
        depth[0, 0] = 1000                                              # one wild value must not flatten the room
        shape = Shape(np.full((200, 300, 3), 128, np.uint8), depth)
        self.assertEqual((float(shape.near.min()), float(shape.near.max())), (0, 1))
        self.assertAlmostEqual(float(shape.near[100, 150]), 0.5, delta=0.02)

    def test_light_does_not_leak_over_the_edge_of_a_near_thing(self):
        """A dark chair in front of a pale wall, a bulb behind it: the chair stays dark up to its edge."""
        rgb = np.full((300, 300, 3), 170, np.uint8)
        rgb[100:, 100:200] = 40
        depth = np.zeros((300, 300), np.float32)
        depth[100:, 100:200] = 1
        shape = Shape(rgb, cv2.GaussianBlur(depth, (0, 0), 1.5))
        added = room_light.bulb_light(shape, Bulb(0.5, 0.6, near=0.25))
        self.assertLess(added[200, 104:196].max(), 0.25 * added[200, 92])


class FileTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.photo = Path(folder.name) / "نور_fused.jpg"
        self.rgb, self.shape = flat_room()
        self.assertTrue(imwrite_any(self.photo, self.rgb))

    def test_saves_at_full_size_beside_the_photo_and_never_over_a_file(self):
        before = self.photo.read_bytes()
        first = room_light.save_version(self.photo, self.shape, [LAMP])
        kept = first.read_bytes()
        second = room_light.save_version(self.photo, self.shape, [Bulb(0.1, 0.1)], 0.5)
        self.assertEqual(first.name, "نور_fused_light.jpg")
        self.assertNotEqual(first, second)
        self.assertTrue(second.stem.endswith("_light"))
        self.assertEqual((first.read_bytes(), self.photo.read_bytes()), (kept, before))
        self.assertEqual(imread_any(first).shape, self.rgb.shape)
        self.assertTrue(is_own_output(first) and is_own_output(second))     # a scan leaves them out

    def test_location_is_not_in_the_new_file(self):
        jpeg = self.photo.read_bytes()
        marker = b"Exif\0\0GPSLatitude"
        self.photo.write_bytes(jpeg[:2] + b"\xff\xe1" + (len(marker) + 2).to_bytes(2, "big") + marker + jpeg[2:])
        saved = room_light.save_version(self.photo, self.shape, [LAMP]).read_bytes()
        self.assertNotIn(b"GPS", saved)
        self.assertNotIn(b"Exif", saved)

    def test_a_failed_save_leaves_nothing_behind(self):
        with mock.patch.object(room_light, "write_image", side_effect=OSError(28, "full")), self.assertRaises(OSError):
            room_light.save_version(self.photo, self.shape, [LAMP])
        self.assertEqual([p.name for p in self.photo.parent.iterdir()], [self.photo.name])


class DepthTests(unittest.TestCase):
    def test_the_weights_are_small_16_bit_and_fit_the_network(self):
        self.assertLess(depth_net.CHECKPOINT.stat().st_size, 60e6)
        weights = torch.load(depth_net.CHECKPOINT, weights_only=True)
        self.assertEqual({value.dtype for value in weights.values()}, {torch.float16})
        self.assertFalse(depth_net.load().training)

    def test_a_photo_of_any_shape_fits(self):
        for height, width in ((3930, 2212), (2212, 3930), (90, 60), (500, 4000)):
            _one, _rgb, rows, columns = depth_net.prepare(np.zeros((height, width, 3), np.uint8)).shape
            self.assertEqual((rows % 14, columns % 14), (0, 0))
            self.assertLessEqual(max(rows, columns), depth_net.LONGEST)

    def test_a_floor_is_nearer_at_the_bottom_without_internet(self):
        rgb = np.full((420, 560, 3), 200, np.uint8)
        for n in range(-12, 13):                                        # floor boards that meet at the horizon
            cv2.line(rgb, (280 + n * 4, 200), (280 + n * 90, 420), (90, 60, 40), 2)
        with mock.patch("socket.socket.connect", side_effect=OSError("no internet")):
            depth = depth_net.depth_map(rgb)
        self.assertGreater(depth[-40:].mean(), depth[: depth.shape[0] // 2].mean())

    def test_the_processor_takes_over_from_a_graphics_card_that_fails(self):
        class Net:
            def __call__(self, photo):
                return torch.arange(4.0).reshape(1, 2, 2)

        def load(device, _checkpoint):
            if device == "cuda":
                raise RuntimeError("CUDA out of memory")
            return Net()
        with mock.patch.object(depth_net, "load", load), mock.patch("torch.cuda.is_available", return_value=True), \
                mock.patch("torch.cuda.empty_cache"):
            self.assertEqual(depth_net.depth_map(np.zeros((56, 56, 3), np.uint8)).shape, (2, 2))


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from ui import room_light as window
        self.ui = window
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.photo = Path(folder.name) / "room_fused.jpg"
        imwrite_any(self.photo, np.full((300, 400, 3), 90, np.uint8))
        self.parent = QWidget()
        self.parent.resize(1200, 800)
        self.problems = []

    def wait(self, done, seconds=20):
        end = time.monotonic() + seconds
        while not done():
            self.app.processEvents()
            time.sleep(0.005)
            self.assertLess(time.monotonic(), end, "nothing happened")

    def open(self, depth=lambda _rgb: np.tile(np.linspace(0, 1, 40, dtype=np.float32), (30, 1))):
        patch = mock.patch.object(self.ui.depth_net, "depth_map", depth)
        patch.start()
        self.addCleanup(patch.stop)
        dialog = self.ui.RoomLightDialog(self.parent, self.photo, "Photo 1")
        dialog.failed.connect(self.problems.append)
        dialog.open()
        self.wait(lambda: dialog.shape is not None or dialog._closed)
        return dialog

    def close(self, dialog):
        self.wait(lambda: not dialog.saving)
        dialog.reject()
        self.ui.QThreadPool.globalInstance().waitForDone()

    def test_opens_with_one_bulb_and_a_drag_moves_it(self):
        dialog = self.open()
        self.assertEqual(len(dialog.bulbs), 1)
        self.assertEqual((dialog.controls[0].value, dialog.controls[0].label.text()), (30, "30%"))
        canvas, before = dialog.canvas, dialog._version
        start = canvas.place(dialog.bulb)
        frame = canvas.frame()
        end = QPointF(frame.left() + 0.8 * frame.width(), frame.top() + 0.7 * frame.height())
        QTest.mousePress(canvas, Qt.LeftButton, Qt.NoModifier, start.toPoint())
        QTest.mouseMove(canvas, end.toPoint())
        QTest.mouseRelease(canvas, Qt.LeftButton, Qt.NoModifier, end.toPoint())
        self.assertAlmostEqual(dialog.bulb.x, 0.8, delta=0.01)
        self.assertAlmostEqual(dialog.bulb.y, 0.7, delta=0.01)
        self.assertGreater(dialog._version, before)
        self.assertEqual(dialog.note.text(), "The light is added by software. It has no real shadows or reflections.")
        self.close(dialog)

    def test_up_to_three_bulbs_and_each_keeps_its_own_settings(self):
        dialog = self.open()
        dialog.controls[0].slider.setValue(80)
        dialog.controls[2].slider.setValue(75)                          # Near / Far
        self.assertAlmostEqual(dialog.bulb.near, 0.25)
        dialog.add_button.click()
        dialog.add_button.click()
        self.assertEqual(len(dialog.bulbs), 3)
        self.assertFalse(dialog.add_button.isEnabled())
        self.assertEqual(len({(bulb.x, bulb.y) for bulb in dialog.bulbs}), 3)
        self.assertAlmostEqual(dialog.bulbs[0].strength, 6.4)
        self.assertAlmostEqual(dialog.bulbs[2].strength, Bulb().strength, delta=0.05)
        dialog.reset_button.click()
        self.assertEqual(dialog.controls[0].label.text(), "30%")
        for _ in range(3):
            dialog.remove_button.click()
        self.assertEqual(dialog.bulbs, [])
        self.assertFalse(dialog.save_button.isEnabled())                # nothing to save
        dialog.dark.slider.setValue(50)
        self.assertTrue(dialog.save_button.isEnabled())
        dialog.reset_button.click()
        self.assertEqual((len(dialog.bulbs), dialog.darkness), (1, 0))
        self.close(dialog)

    def test_holding_shows_the_original_without_handles(self):
        dialog = self.open()
        QTest.mousePress(dialog.hold_button, Qt.LeftButton)
        self.assertFalse(dialog.canvas.handles)
        self.assertEqual(dialog.canvas.image, self.ui.to_image(dialog.sharp))
        QTest.mouseRelease(dialog.hold_button, Qt.LeftButton)
        self.assertTrue(dialog.canvas.handles)
        self.assertNotEqual(dialog.canvas.image, self.ui.to_image(dialog.sharp))
        self.close(dialog)

    def test_save_writes_a_new_file_without_handles_and_says_so(self):
        dialog = self.open()
        dialog.save_button.click()
        self.wait(lambda: not dialog.saving)
        saved = self.photo.with_name("room_fused_light.jpg")
        self.assertIn(saved.name, dialog.toast._text)
        rgb = cv2.cvtColor(imread_any(self.photo), cv2.COLOR_BGR2RGB)
        expected = room_light.relight(rgb, dialog.shape, dialog.bulbs)
        found = cv2.cvtColor(imread_any(saved), cv2.COLOR_BGR2RGB)
        self.assertLessEqual(np.abs(found.astype(int) - expected).max(), 6)     # only JPEG
        self.close(dialog)

    def test_a_failed_save_is_said_and_the_window_stays(self):
        dialog = self.open()
        with mock.patch.object(room_light, "write_image", side_effect=OSError(28, "full")):
            dialog.save_button.click()
            self.wait(lambda: not dialog.saving)
        self.assertIn("could not be saved", dialog.toast._text)
        QTest.qWait(400)
        place, area = dialog.toast.geometry(), dialog.canvas.geometry()
        self.assertTrue(area.contains(place))
        self.assertLessEqual(abs(place.center().x() - area.center().x()), 1)
        self.assertEqual(place.y(), area.y() + 16)
        self.assertTrue(dialog.isVisible())
        self.close(dialog)

    def test_closing_during_a_save_waits_for_the_file(self):
        dialog = self.open()
        dialog.save_button.click()
        dialog.reject()
        self.assertFalse(dialog._closed)
        self.wait(lambda: dialog._closed)
        self.assertTrue(self.photo.with_name("room_fused_light.jpg").exists())

    def test_a_missing_model_or_photo_closes_with_a_plain_message(self):
        real = depth_net.depth_map
        self.open(lambda rgb: real(rgb, self.photo.with_name("missing.pt")))
        self.assertEqual(self.problems, [self.ui.NO_DEPTH])
        self.photo.unlink()
        self.open()
        self.assertEqual(self.problems[1:], [self.ui.NO_PHOTO])

    def test_the_menu_opens_it_only_for_a_finished_photo(self):
        from ui.main_window import MainWindow
        window = MainWindow()
        self.addCleanup(window.close)
        action = next(a for a in window.module_menu.actions() if a.text() == "Room Light (AI)")
        with mock.patch("ui.main_window.RoomLightDialog") as dialog, mock.patch.object(window, "say_not_done") as said:
            action.trigger()
            dialog.assert_not_called()
            self.assertIn("finished photo", said.call_args[0][0])
            window.results[0] = (self.photo, self.photo)
            with mock.patch.object(window, "selected_index", return_value=0):
                action.trigger()
            dialog.assert_called_once_with(window, self.photo, "Photo 1")

    def test_the_light_tool_opens_the_same_window_and_is_off_without_a_finished_photo(self):
        from ui.main_window import MainWindow
        window = MainWindow()
        self.addCleanup(window.close)
        tool = window.light_button
        self.assertIs(window.tool_column.buttons[-1], tool)
        self.assertTrue(tool.ai)
        self.assertFalse(tool.isEnabled())
        self.assertEqual(tool.toolTip(), "Room Light works on a finished photo. Select one first.")
        with mock.patch("ui.main_window.RoomLightDialog") as dialog, mock.patch.object(window, "selected_index", return_value=0):
            window.update_sky_buttons()
            self.assertIn("Process this photo first", tool.toolTip())
            window.results[0] = (self.photo, self.photo)
            window.update_sky_buttons()
            self.assertTrue(tool.isEnabled())
            self.assertNotIn("works on", tool.toolTip())
            tool.click()
            dialog.assert_called_once_with(window, self.photo, "Photo 1")


if __name__ == "__main__":
    unittest.main()
