"""The "Run on this photo" button and "Process from the start": what runs, what is saved, and that no other photo changes."""

import json
import os
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from core.image_io import extra_path, imread_any, imwrite_any
from core.prototype import fuse_to_image
from processing import tonesync
from tests.test_honest_failures import FULL
from tests.test_manual import ManualRunTests as _ManualRunTests


TONE_STEP = tonesync.tone_step          # the tests replace it in the window


def files(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in Path(folder).rglob("*") if p.is_file()}


class RunOneTests(_ManualRunTests):
    def settle_all(self):
        w = self.window
        self.wait()
        while w._post_thread is not None or w._thread is not None or w._match_next is not None or w._checks_left:
            self.settle()
            self.wait()

    def press(self, step, index=0):
        """Click the button of `step` for one photo. Returns the pipeline steps that really ran, in order."""
        w, ran = self.window, []
        w.list.setCurrentItem(w.bracket_items[index])
        w.pick_step(step)
        button = w.run_buttons[step]
        self.assertFalse(button.isHidden())
        self.assertTrue(button.isEnabled(), step)
        changed = w.on_step_changed

        def note(photo, name, status, text):
            self.assertEqual(photo, index)
            if status in ("running", "skipped", "done") and name not in ran:
                ran.append(name)
            changed(photo, name, status, text)
        with mock.patch.object(w, "on_step_changed", side_effect=note):
            button.click()
            self.settle_all()
        return ran

    def test_each_module_runs_itself_and_what_depends_on_it_for_one_photo(self):
        self.scan(2)
        self.process()
        w = self.window
        other = files(w.results[1][1].parent)
        own = w.results[0][1].name
        for step, expected in {
                "scene": ["scene", "enhance", "sky", "web"], "colour": ["enhance", "sky", "web"], "sky": ["sky", "web"],
                "export": ["web"]}.items():
            with self.subTest(step=step), mock.patch("ui.main_window.fuse_to_image", side_effect=AssertionError("merged again")):
                self.assertEqual(self.press(step), expected)
                self.assertEqual(w.status.text().split(" in ")[0], "Photo 1 updated")
        for step in ("exposures", "merge", "straighten"):       # Straighten was off when it was merged
            w.straighten.setChecked(step == "straighten")
            ran = self.press(step)
            self.assertEqual(ran[0], "memory")
            for name in ("merge", "enhance", "scene", "sky", "web"):
                self.assertIn(name, ran)
        after = files(w.results[1][1].parent)
        self.assertEqual({k: v for k, v in after.items() if own not in k}, {k: v for k, v in other.items() if own not in k})
        self.assertEqual([self.state(i) for i in range(2)], ["done", "done"])
        self.assertEqual((w.progress.value(), w.progress.maximum(), w.count_label.text()), (2, 2, "2 of 2 done"))
        self.assertEqual([row["status"] for row in self.jobs()], ["complete"] * 2)

    def test_the_result_is_the_one_of_a_whole_run(self):
        self.scan(1)
        self.process()
        out = self.window.results[0][1]
        before = out.read_bytes()
        for step in ("merge", "scene", "colour", "sky"):
            self.press(step)
            self.assertEqual(out.read_bytes(), before, step)

    def test_the_module_bar_counts_while_it_runs(self):
        self.scan(1)
        self.process()
        w, seen = self.window, []
        show = w.strip.show_photo

        def look(photo, live=False, running=False):
            show(photo, live, running)
            if running:
                seen.append({name for name, cell in w.strip.cells.items() if cell.since is not None})
        with mock.patch.object(w.strip, "show_photo", side_effect=look):
            self.press("colour")
        self.assertIn({"colour"}, seen)
        self.assertFalse(w.strip._clock.isActive())
        for step in ("merge", "colour", "sky", "export"):
            self.assertTrue(w.strip.cells[step].time_text(), step)
        self.assertEqual(w.strip.cells["match"].time_text(), "")

    def test_a_failure_keeps_the_photo(self):
        self.scan(1)
        self.process()
        w, out = self.window, self.window.results[0][1]
        before, row, room = out.read_bytes(), w.bracket_items[0].text(), dict(w._auto[0]["room"])
        w.brighten_rooms.setChecked(True)
        self.web.side_effect = FULL
        for step in ("merge", "colour"):
            self.press(step)
            self.assertEqual(out.read_bytes(), before)
            self.assertIn(row, w.bracket_items[0].text())
            self.assertEqual((w._auto[0]["room"], w._run_one), (room, None))

    def test_the_brighten_switch_counts_for_the_photo_that_runs(self):
        self.scan(2)
        self.process()
        w = self.window
        w.brighten_rooms.setChecked(True)
        with mock.patch("ui.main_window.lift_dark_room", side_effect=lambda image, dark: np.minimum(image, 200)) as lift:
            self.press("colour", 1)
        lift.assert_called_once()
        self.assertEqual([w._auto[i]["room"]["brighten_rooms"] for i in range(2)], [False, True])
        w = self.reopen_same()
        self.assertEqual([w._auto[i]["room"]["brighten_rooms"] for i in range(2)], [False, True])
        self.assertFalse(w.brighten_rooms.isChecked())          # the shoot's own setting did not change

    def test_check_reads_the_files_again_and_writes_nothing(self):
        self.scan(2)
        self.process()
        w = self.window
        before = files(self.dir / "fused")
        with mock.patch("ui.main_window.check_bracket",
                        return_value={"verdict": "warn", "reasons": ["x"], "metrics": {}}) as check:
            w.list.setCurrentItem(w.bracket_items[1])
            w.pick_step("check")
            w.run_buttons["check"].click()
            self.assertFalse(w.process_button.isEnabled())
            self.wait()
        check.assert_called_once_with([f["path"] for f in w.brackets[1]])
        self.assertEqual([w._quality[i]["verdict"] for i in range(2)], ["ok", "warn"])
        self.assertEqual(files(self.dir / "fused"), before)
        self.assertTrue(w.process_button.isEnabled())

    def test_a_photo_that_was_never_processed_is_saved_as_done(self):
        self.scan(3)
        w = self.window
        for step in ("match", "export"):
            w.list.setCurrentItem(w.bracket_items[1])
            self.assertFalse(w.run_buttons[step].isEnabled())
        self.press("colour", 1)                                 # needs everything before it
        self.assertEqual([self.state(i) for i in range(3)], ["ready", "done", "ready"])
        self.press("merge", 2)
        self.assertEqual(w.process_button.text(), "Process all")
        w = self.reopen_same()
        self.assertEqual((sorted(w.results), w.count_label.text()), ([1, 2], "2 of 3 done"))
        w.ask_resume.assert_not_called()

    def test_one_photo_of_a_stopped_shoot_leaves_the_rest_to_resume(self):
        self.cancel_after_one()
        w = self.window
        first = w.results[0][1].read_bytes()
        self.press("merge", 2)
        self.assertEqual([row["status"] for row in self.jobs()], ["complete", "pending", "complete"])
        self.assertEqual((w.process_button.text(), w._cancelled_run), ("Resume", True))
        self.assertEqual(w.results[0][1].read_bytes(), first)
        with mock.patch("ui.main_window.fuse_to_image", wraps=fuse_to_image) as fuse:
            w._ignore_clicks_until = 0.0
            w.process_button.click()
            self.wait()
        self.assertEqual(fuse.call_count, 1)                    # only the one that was left
        self.assertEqual([row["status"] for row in self.jobs()], ["complete"] * 3)

    def test_process_from_the_start_after_a_stop(self):
        w = self.window
        w.update_menus()
        self.assertFalse(w.restart_action.isEnabled())
        self.cancel_after_one()
        w.update_menus()
        self.assertTrue(w.restart_action.isEnabled())
        w.contrast.setEnabled(True)
        with mock.patch("ui.main_window.fuse_to_image", wraps=fuse_to_image) as fuse:
            w.restart_action.trigger()
            self.wait()
        self.assertEqual(fuse.call_count, 3)
        self.assertEqual([row["status"] for row in self.jobs()], ["complete"] * 3)
        w.update_menus()
        self.assertEqual((w.restart_action.isEnabled(), w.process_button.text()), (False, "Process again"))

    def test_match_changes_one_photo_as_the_whole_shoot_would(self):
        self.scan(4)
        self.process()
        w = self.window
        paths = [w.results[i][1] for i in range(4)]
        room = np.random.default_rng(1).integers(-12, 12, (300, 400, 3)) + np.linspace(60, 190, 400)[None, :, None]
        for path, light in zip(paths, (0, 14, 28, -25)):
            imwrite_any(path, np.clip(room + light, 0, 255).astype(np.uint8))
        w.tone_sync.setChecked(True)
        whole = self.dir / "whole"
        whole.mkdir()
        for path in paths:
            (whole / path.name).write_bytes(path.read_bytes())
        before = [path.read_bytes() for path in paths]
        self.assertEqual(self.press("match", 3), ["tone", "web"])
        self.assertEqual([path.read_bytes() for path in paths[:3]], before[:3])
        self.assertNotEqual(paths[3].read_bytes(), before[3])
        self.assertEqual(extra_path(paths[3], "_untoned").read_bytes(), before[3])
        self.assertIn("tone matched", w.bracket_items[3].text())
        once = paths[3].read_bytes()
        self.press("match", 3)                                  # from the photo before matching: not matched twice
        self.assertEqual((paths[3].read_bytes(), w.bracket_items[3].text().count("tone ")), (once, 1))
        TONE_STEP([{"name": p.stem, "out_path": whole / p.name, "source_path": p, "group": "interior"} for p in paths],
                           db_path=self.dir / "t.db")
        np.testing.assert_array_equal(imread_any(whole / paths[3].name, 1), imread_any(paths[3], 1))

    def test_a_matched_shoot_matches_the_photo_again_after_an_earlier_step(self):
        self.scan(3)
        self.process()
        self.window.tone_sync.setChecked(True)
        self.assertEqual(self.press("colour"), ["enhance", "sky", "web", "tone"])
        self.assertIsNone(self.window._run_one)


# Only the new tests: the inherited ones already run in test_manual.
for _name in [name for name in dir(_ManualRunTests) if name.startswith("test_")]:
    setattr(RunOneTests, _name, None)
del _ManualRunTests


if __name__ == "__main__":
    unittest.main()
