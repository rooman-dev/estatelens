"""Values set by hand: which steps run again, what is saved, and what a failure leaves behind."""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np

from core import manual, truevertical
from core.image_io import WriteError
from core.staged import StagedOutput
from processing import datashield
from processing import scenesense
from processing.adjust import adjust
from tests.test_honest_failures import FULL, RunTests as _RunTests
from ui.main_window import MainWindow


class ValueTests(unittest.TestCase):
    def test_a_photo_without_manual_values_gets_the_shoots(self):
        shoot = manual.defaults()
        shoot["colour"]["clahe_clip"] = 2.0
        self.assertEqual(manual.effective(shoot)["colour"]["clahe_clip"], 2.0)
        own = manual.effective(shoot, {"colour": {**shoot["colour"], "clahe_clip": 1.2}})
        self.assertEqual(own["colour"]["clahe_clip"], 1.2)
        self.assertEqual(shoot["colour"]["clahe_clip"], 2.0)

    def test_the_earliest_changed_step_decides(self):
        old = manual.effective(manual.defaults())
        self.assertIsNone(manual.first_change(old, manual.effective(manual.defaults())))
        new = manual.copy(old)
        new["colour"]["saturation"] = 1.5
        self.assertEqual(manual.first_change(old, new), "colour")
        new["straighten"]["angle"] = 2.0
        self.assertEqual(manual.first_change(old, new), "straighten")

    def test_saved_options_read_back(self):
        shoot = manual.defaults()
        shoot["colour"]["saturation"] = 1.4
        shoot["room"]["brighten_rooms"] = True
        self.assertEqual(manual.shoot_values(manual.shoot_options(shoot)), shoot)
        self.assertEqual(manual.shoot_values({}), manual.defaults())


class TurnTests(unittest.TestCase):
    """An angle set by hand turns the photo the way the automatic step would."""

    def corridor(self):
        image = np.full((900, 600, 3), 90, np.uint8)
        for x in range(60, 600, 60):                        # walls that lean in towards the top
            cv2.line(image, (x, 899), (int(300 + (x - 300) * 0.8), 0), (230, 230, 230), 5)
        return image

    def test_the_automatic_angle_by_hand_gives_the_automatic_picture(self):
        image, info = self.corridor(), {}
        auto, note = truevertical.straighten(image, 700, info=info)
        turn = info["turn"]
        self.assertTrue(note.startswith("perspective"), note)
        self.assertGreater(turn.angle, 1)                   # leaning in at the top is a positive tilt
        np.testing.assert_array_equal(turn.automatic(image), auto)
        by_hand = turn.by_hand(image, turn.angle)
        self.assertEqual(by_hand.shape, auto.shape)
        self.assertLess(np.abs(by_hand.astype(int) - auto).mean(), 0.5)
        self.assertLess(truevertical.measure_verticality(turn.by_hand(image, turn.angle))[0],
                        truevertical.measure_verticality(turn.by_hand(image, turn.angle / 2))[0])

    def test_zero_is_the_untouched_photo_and_flat_photos_can_be_turned(self):
        image, info = np.full((300, 400, 3), 120, np.uint8), {}
        out, note = truevertical.straighten(image, None, angle=0.0, info=info)
        self.assertIs(out, image)
        out, note = truevertical.straighten(image, None, angle=-10.0)
        self.assertLess(out.shape[1], 400)
        self.assertEqual(note, "perspective -10.0 deg by hand")
        self.assertEqual(info["turn"].angle, 0)


class AdjustTests(unittest.TestCase):
    ramp = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, axis=2)

    def test_neutral_is_the_same_photo(self):
        self.assertIs(adjust(self.ramp), self.ramp)

    def test_each_slider_moves_what_its_name_says(self):
        grey = self.ramp[0, :, 0].astype(int)
        for value in (-50, 50):
            sign = np.sign(value)
            with self.subTest(value=value):
                out = adjust(self.ramp, brightness=value)[0].astype(int)
                self.assertTrue(((out[60:200, 0] - grey[60:200]) * sign > 20).all())
                self.assertEqual((out[0, 0], out[255, 0]), (0, 255))
                warm = adjust(self.ramp, warmth=value)[0].astype(int)
                self.assertGreater((warm[128, 0] - warm[128, 2]) * sign, 20)
                dark = adjust(self.ramp, shadows=value)[0].astype(int)
                self.assertGreater((dark[40, 0] - 40) * sign, 8)
                self.assertLess(abs(dark[200] - 200).max(), 2)
                for picture in (out, warm, dark):       # never a darker result for a lighter tone
                    self.assertTrue((np.diff(picture, axis=0) >= 0).all())

    def test_shadows_keep_the_colour(self):
        colour = np.full((4, 4, 3), (60, 30, 20), np.uint8)
        red, green, blue = adjust(colour, shadows=50)[0, 0].astype(float)
        self.assertAlmostEqual(red / green, 2, delta=0.1)
        self.assertAlmostEqual(green / blue, 1.5, delta=0.1)


class StagedOutputTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.out = self.dir / "a.jpg"
        for name in ("a.jpg", "extras/a_nosky.jpg", "web/a_web.jpg"):
            (self.dir / name).parent.mkdir(exist_ok=True)
            (self.dir / name).write_text("old " + name)

    def files(self):
        return {p.relative_to(self.dir).as_posix(): p.read_text() for p in self.dir.rglob("*") if p.is_file()}

    def test_commit_replaces_all_files_and_removes_what_is_out_of_date(self):
        with StagedOutput(self.out) as stage:
            stage.path.write_text("new")
            (stage.folder / "web").mkdir()
            (stage.folder / "web" / "a_web.jpg").write_text("new web")
            stage.commit()
        self.assertEqual(self.files(), {"a.jpg": "new", "web/a_web.jpg": "new web"})

    def test_without_commit_nothing_changes(self):
        before = self.files()
        with self.assertRaises(ValueError), StagedOutput(self.out) as stage:
            stage.path.write_text("new")
            raise ValueError
        self.assertEqual(self.files(), before)

    def test_a_file_that_cannot_be_replaced_puts_the_others_back(self):
        before, real = self.files(), os.replace

        def locked(source, target):
            if Path(target) == self.out and Path(source).name == "a.jpg":
                raise PermissionError("in use")
            real(source, target)
        with StagedOutput(self.out) as stage:
            stage.path.write_text("new")
            (stage.folder / "web").mkdir()
            (stage.folder / "web" / "a_web.jpg").write_text("new web")
            with mock.patch("core.staged.os.replace", side_effect=locked), self.assertRaises(WriteError):
                stage.commit()
        self.assertEqual(self.files(), before)


class ManualRunTests(_RunTests):
    """In the window, on tiny photos, with the sky and web steps replaced by stand-ins."""

    def change(self, index, control, value):
        w = self.window
        w.list.setCurrentItem(w.bracket_items[index])
        control.setValue(value)
        w._post_timer.stop()
        w.reprocess_selected()
        self.settle()

    def reopen_same(self, choice=None):
        self.window.close()
        self.window = MainWindow()
        self.addCleanup(self.window.close)
        self.window.ask_resume = mock.Mock(return_value=choice)
        self.window._ignore_clicks_until = 0.0
        self.window.set_input(self.dir)
        self.wait()
        self.wait()
        return self.window

    def saved(self, i):
        return json.loads(self.jobs()[i]["settings"])["manual"]

    def test_only_the_changed_photo_and_only_its_later_steps_run_again(self):
        self.scan(2)
        self.process()
        first, second = (self.window.results[i][1] for i in range(2))
        before = first.read_bytes(), second.read_bytes()
        with mock.patch("ui.main_window.fuse_to_image", side_effect=AssertionError("merged again")):
            self.change(0, self.window.contrast, 300)
        self.assertNotEqual(first.read_bytes(), before[0])
        self.assertEqual(second.read_bytes(), before[1])
        self.assertEqual(self.saved(0)["colour"]["clahe_clip"], 3.0)
        self.assertEqual(self.saved(1), {})
        self.assertNotIn("Updating", self.window.bracket_items[0].text())

    def test_a_failed_later_step_keeps_the_old_file_and_values(self):
        self.scan(1)
        self.process()
        w, out = self.window, self.window.results[0][1]
        before, row = out.read_bytes(), w.bracket_items[0].text()
        for cached in (True, False):
            with self.subTest(cached=cached):
                if not cached:
                    w._fused_cache.clear()
                self.web.side_effect = FULL
                self.change(0, w.contrast, 300)
                self.web.side_effect = None
                self.assertEqual(out.read_bytes(), before)
                self.assertEqual(w.post_settings(0), (1.5, 1.1))
                self.assertIn(f"{row} · adjustment not applied", w.bracket_items[0].text())
                self.assertEqual(self.saved(0), {})
                self.assertEqual(list(out.parent.glob(".update_*")), [])

    def test_a_finished_shoot_reopens_as_done_with_its_values(self):
        self.scan(2)
        self.process()
        self.change(1, self.window.contrast, 300)
        w = self.reopen_same()
        w.ask_resume.assert_not_called()
        self.assertEqual([self.state(i) for i in range(2)], ["done", "done"])
        self.assertEqual(w.count_label.text(), "2 of 2 done")
        self.assertEqual([w.post_settings(i)[0] for i in range(2)], [1.5, 3.0])
        out = w.results[0][1]
        w.close()
        out.unlink()                                    # one file is gone: that photo is not done
        w = self.reopen_same()
        w.ask_resume.assert_called_once()
        self.assertEqual(self.state(0), "ready")

    def test_start_over_and_process_keep_manual_values(self):
        self.scan(2)
        self.change(0, self.window.contrast, 250)       # before it is processed
        self.assertEqual(self.window.results, {})
        self.process()
        self.assertEqual(self.saved(0)["colour"]["clahe_clip"], 2.5)
        made = self.window.results[0][1].read_bytes()
        self.assertEqual(self.process(), ["done", "done"])
        self.assertEqual(self.window.results[0][1].read_bytes(), made)
        self.assertEqual((self.saved(0)["colour"]["clahe_clip"], self.saved(1)), (2.5, {}))

    def test_resume_uses_the_manual_value_of_a_waiting_photo(self):
        self.cancel_after_one()
        self.change(2, self.window.contrast, 300)       # still waiting: saved with its job
        self.assertEqual(self.saved(2)["colour"]["clahe_clip"], 3.0)
        used = []
        from ui.main_window import enhance_and_save
        self.patch("ui.main_window.enhance_and_save",
                   side_effect=lambda image, out, *a: used.append(a) or enhance_and_save(image, out, *a))
        self.reopen_same("resume")
        self.assertEqual(used, [(2.1, 1.1), (3.0, 1.1)])


    def test_an_angle_runs_straighten_and_later_steps_even_where_auto_declined(self):
        self.scan(1)
        self.window.straighten.setChecked(True)
        self.process()
        w, out = self.window, self.window.results[0][1]
        automatic = out.read_bytes()
        w.pick_step("straighten")
        w.list.setCurrentItem(w.bracket_items[0])
        self.assertEqual(w.angle.value(), 0)                # these blurry blocks have no lines: left alone
        ran = []
        with mock.patch("ui.main_window.fuse_to_image", side_effect=AssertionError("merged again")):
            real = w.on_correction_step
            with mock.patch.object(w, "on_correction_step", side_effect=lambda i, step, status, note: (
                    ran.append(step) if status == "running" else None, real(i, step, status, note))):
                self.change(0, w.angle, 45)
            self.assertEqual(ran, ["straighten", "scene", "enhance", "sky", "web"])
            self.assertNotEqual(out.read_bytes(), automatic)
            self.assertIn("straightened 4.5° by hand", w.bracket_items[0].text())
            self.assertEqual(self.saved(0), {"straighten": {"angle": 4.5}})
            self.change(0, w.angle, 0)
        self.assertEqual(out.read_bytes(), automatic)       # 0 is the photo as it was merged
        self.assertIn("set to 0 by hand", w.bracket_items[0].text())
        w = self.reopen_same()
        self.assertEqual(w.values(0)["straighten"]["angle"], 0)

    def test_new_colour_sliders_change_the_file_and_do_not_teach_echolearn(self):
        self.scan(1)
        self.process()
        w, out = self.window, self.window.results[0][1]
        with mock.patch("ui.main_window.echolearn.log_adjustment") as learned:
            for slider in (w.brightness, w.warmth, w.shadows, w.angle):
                before = out.read_bytes()
                w.list.setCurrentItem(w.bracket_items[0])
                slider.setSliderDown(True)
                slider.setValue(30)
                slider.setSliderDown(False)
                w._post_timer.stop()
                w.reprocess_selected()
                self.settle()
                self.assertNotEqual(out.read_bytes(), before)
            learned.assert_not_called()
            w.contrast.setSliderDown(True)
            w.contrast.setValue(200)
            w.contrast.setSliderDown(False)
            learned.assert_called_once()
            self.assertEqual(learned.call_args.args[1:], ("clahe_clip", 1.5, 2.0))

    def test_an_export_change_makes_only_the_web_copy(self):
        self.scan(1)
        self.process()
        w, out = self.window, self.window.results[0][1]
        self.assertEqual(self.web.call_args.kwargs, {})             # nothing changed: the usual web copy
        before = out.read_bytes()
        w._fused_cache.clear()                                      # as after reopening the shoot
        w.list.setCurrentItem(w.bracket_items[0])
        w.pick_step("export")
        for press, wanted in (
                (1600, {"max_long_edge": 1600, "quality": 85, "keep_gps": False}),
                (0, {"max_long_edge": None, "quality": 85, "keep_gps": False}),
                (w.keep_gps.switch, {"max_long_edge": None, "quality": 85, "keep_gps": True})):
            self.web.reset_mock()
            with mock.patch("ui.main_window.colour_and_save", side_effect=AssertionError("made again")), \
                    mock.patch("ui.main_window.fuse_to_image", side_effect=AssertionError("merged again")):
                if isinstance(press, int):
                    w.web_size.display(press)
                    w.web_size.box.activated.emit(w.web_size.box.currentIndex())
                else:
                    press.click()
                w._post_timer.stop()
                w.reprocess_selected()
                self.settle()
            self.web.assert_called_once()
            self.assertEqual(self.web.call_args.kwargs, wanted)
        self.assertEqual(out.read_bytes(), before)
        self.assertFalse(w.keep_gps.warning.isHidden())
        self.assertEqual(w.keep_gps.warning.text(), "Location will stay in the photo")
        self.assertIn("web ✓", w.bracket_items[0].text())
        self.assertEqual(self.saved(0)["export"], {"web_size": 0, "web_quality": 85, "keep_gps": True})
        self.change(0, w.contrast, 300)                             # a later change keeps the choice
        self.assertEqual(self.web.call_args.kwargs, wanted)
        w = self.reopen_same()
        w.list.setCurrentItem(w.bracket_items[0])
        self.assertEqual((w.web_size.value, w.keep_gps.value), (0, True))

    def test_a_failed_export_keeps_the_old_web_copy(self):
        self.scan(1)
        self.process()
        w, out = self.window, self.window.results[0][1]
        web = datashield.web_path(out)
        web.parent.mkdir(exist_ok=True)
        web.write_bytes(b"the old copy")
        self.web.side_effect = FULL
        self.change(0, w.web_quality.slider, 70)
        self.assertEqual(web.read_bytes(), b"the old copy")
        self.assertEqual(w.values(0)["export"]["web_quality"], 85)
        self.assertIn("adjustment not applied", w.bracket_items[0].text())

    def test_no_web_copy_is_made_while_web_export_is_off(self):
        self.scan(1)
        self.window.web_export.setChecked(False)
        self.process()
        w = self.window
        self.web.reset_mock()
        self.assertFalse(w.web_quality.slider.isEnabled())
        self.change(0, w.web_quality.slider, 70)
        self.web.assert_not_called()
        self.assertEqual(self.saved(0)["export"]["web_quality"], 70)

    def test_auto_switch_and_reset(self):
        self.scan(1)
        self.process()
        w, out = self.window, self.window.results[0][1]
        automatic = out.read_bytes()
        w.list.setCurrentItem(w.bracket_items[0])
        tools = w.tools["colour"]
        self.assertEqual((tools.auto.isChecked(), tools.reset.isEnabled(), tools.copy.isEnabled()), (True, False, False))
        self.change(0, w.contrast, 300)
        by_hand = out.read_bytes()
        self.assertEqual((tools.auto.isChecked(), tools.reset.isEnabled()), (False, True))
        self.assertTrue(w.tools["export"].auto.isChecked())         # only the step that was changed

        def press(button):
            button.click()
            w._post_timer.stop()
            w.reprocess_selected()
            self.settle()
        press(tools.auto)
        self.assertEqual((out.read_bytes(), w.contrast.value(), self.saved(0)), (automatic, 150, {}))
        press(tools.auto)                                           # off again: the same values come back
        self.assertEqual((out.read_bytes(), w.contrast.value()), (by_hand, 300))
        press(tools.reset)
        self.assertEqual((out.read_bytes(), w.contrast.value(), self.saved(0)), (automatic, 150, {}))
        self.assertTrue(tools.auto.isChecked())
        self.assertFalse(tools.reset.isEnabled())
        press(tools.auto)                                           # nothing to bring back: the photo stays
        self.assertEqual(out.read_bytes(), automatic)
        self.assertFalse(tools.auto.isChecked())

    def test_brighten_dark_rooms_is_off_saved_with_the_shoot_and_follows_the_corrected_scene(self):
        lift = mock.Mock(side_effect=lambda image, indoors: image // 2 + 100 if indoors else image)
        self.patch("ui.main_window.lift_dark_room", new=lift)

        def classify(image, source, db_path):
            scenesense._log_row(db_path, "classify_scene", "other", 1.0, image, {}, source)
            return "other", 1.0
        self.patch("ui.main_window.classify_scene", side_effect=classify)
        self.patch("ui.main_window.is_exterior", return_value=(False, 1.0))
        self.scan(2)
        self.process()
        w = self.window
        lift.assert_not_called()                                    # off unless the user turns it on
        plain = w.results[0][1].read_bytes()
        w.brighten_rooms.setChecked(True)
        self.assertTrue(w.can_reset("colour"))
        self.process()
        lifted = w.results[0][1].read_bytes()
        self.assertNotEqual(lifted, plain)
        self.assertEqual([call.args[1] for call in lift.call_args_list], [True, True])
        w.list.setCurrentItem(w.bracket_items[0])
        w.correct_scene(0, "exterior")                              # the user knows better than SceneSense
        self.settle()
        self.assertEqual(w.results[0][1].read_bytes(), plain)
        w.correct_scene(0, "kitchen")
        self.settle()
        self.assertEqual(w.results[0][1].read_bytes(), lifted)
        w.correct_scene(0, "exterior")
        self.settle()
        w = self.reopen_same()
        self.assertTrue(w.brighten_rooms.isChecked())
        self.change(0, w.brightness, 10)                            # made again from the start: still outdoors
        self.assertFalse(lift.call_args.args[1])
        self.change(1, w.brightness, 10)
        self.assertTrue(lift.call_args.args[1])
        w.reset_step("colour")
        self.assertFalse(w.brighten_rooms.isChecked() or w._shoot["room"]["brighten_rooms"])

    def test_copy_to_all_asks_and_changes_only_that_step(self):
        self.scan(3)
        self.process()
        w = self.window
        self.change(1, w.brightness, 20)                            # stays: another step's copy leaves it alone
        self.change(2, w.web_quality.slider, 70)
        self.change(0, w.web_quality.slider, 70)
        files = [w.results[i][1].read_bytes() for i in range(3)]
        w.ask_copy = mock.Mock(return_value=False)
        w.tools["export"].copy.click()
        w.ask_copy.assert_called_once_with("Export", 1, 1)          # photo 3 has these values already
        self.assertNotIn("export", w._manual.get(1, {}))
        self.assertEqual(w._post_queue, [])
        w.ask_copy.return_value = True
        self.web.reset_mock()
        with mock.patch("ui.main_window.echolearn.log_adjustment") as learned:
            w.tools["export"].copy.click()
            w._post_timer.stop()
            w.reprocess_selected()
            self.settle()
            learned.assert_not_called()
        self.web.assert_called_once()
        self.assertEqual(self.saved(1)["export"]["web_quality"], 70)
        self.assertEqual(self.saved(1)["colour"]["brightness"], 20)
        self.assertEqual([w.results[i][1].read_bytes() for i in range(3)], files)
        w.tools["export"].copy.click()                              # nothing left to change: no question
        self.assertEqual(w.ask_copy.call_count, 2)

    def test_copy_to_all_of_photos_that_are_not_processed_yet(self):
        self.scan(2)
        w = self.window
        self.change(0, w.angle, 30)
        w.ask_copy = mock.Mock(return_value=True)
        w.tools["straighten"].copy.click()
        w.ask_copy.assert_called_once_with("Straighten", 1, 0)
        w._post_timer.stop()
        self.process()
        self.assertEqual(self.saved(1), {"straighten": {"angle": 3.0}})
        self.assertIn("straightened 3.0° by hand", w.bracket_items[1].text())

    def test_the_question_says_how_many_photos_change(self):
        w, said = self.window, []
        with mock.patch("ui.main_window.QMessageBox.exec",
                        lambda box: said.append((box.text(), box.informativeText(), box.defaultButton().text()))):
            self.assertFalse(w.ask_copy("Colour", 4, 3))
        text, more, default = said[0]
        self.assertIn("4 photos will change", text)
        self.assertIn("3 finished", more)
        self.assertEqual(default, "Cancel")

    def test_cancel_leaves_the_photos_that_were_still_waiting(self):
        self.scan(2)
        self.process()
        w = self.window
        before = w.results[1][1].read_bytes()
        w._manual[1] = {"colour": {**manual.COLOUR, "clahe_clip": 3.0}}
        w._post_queue, w._busy, w._worker, w._ignore_clicks_until = [1], True, mock.Mock(), 0.0
        w.process_or_cancel()
        w._busy, w._worker = False, None
        self.assertEqual((w._post_queue, w.values(1)["colour"]["clahe_clip"]), ([], 1.5))
        self.assertEqual(w.results[1][1].read_bytes(), before)

    def test_dragging_shows_a_quick_preview_and_writes_nothing(self):
        self.scan(1)
        self.process()
        w, out = self.window, self.window.results[0][1]
        w.list.setCurrentItem(w.bracket_items[0])
        w.pick_step("straighten")
        before, shown = out.read_bytes(), w.after_pane.frame()
        w.angle.setSliderDown(True)
        w.angle.setValue(60)
        self.assertEqual(w._quick, (0, "straighten"))
        self.assertFalse(w._post_timer.isActive())
        self.assertEqual(out.read_bytes(), before)
        w.angle.setSliderDown(False)
        self.assertTrue(w._post_timer.isActive())
        w._post_timer.stop()
        w.reprocess_selected()
        self.settle()
        self.assertIsNone(w._quick)
        self.assertNotEqual(out.read_bytes(), before)


for _name in dir(_RunTests):                            # the shared fixture's own tests run in their own file
    if _name.startswith("test_") and _name not in vars(ManualRunTests):
        setattr(ManualRunTests, _name, None)
del _RunTests


if __name__ == "__main__":
    unittest.main()
