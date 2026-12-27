"""Failures are reported as they are: amber rows, checks before a run, plain messages, Urdu paths."""

import errno
import json
from contextlib import closing
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

from core import memory_guard, preflight, scheduler
from core.image_io import WriteError, imwrite_any, write_image
from core.prototype import NO_EXIF_WARNING, unsupported_warning
from processing import aeroswap, datashield, scenesense
from ui import messages
from ui.main_window import FuseSettings, FuseWorker, MainWindow
from ui.steps import Photo, tell
from ui.widgets import new_pipeline_record, update_pipeline_record

app = QApplication.instance() or QApplication([])
EXIFTOOL = shutil.which("exiftool")
URDU = "گھر کی تصاویر"
FULL = WriteError(errno.ENOSPC, "No space left on device", "x.jpg")
JARGON = ("[WinError", "[Errno", "fused", "EXIF", "de-ghost", "OpenCV")


def photo(level=1.0):
    small = np.random.default_rng(0).integers(40, 160, (12, 18, 3), np.uint8)
    return np.clip(cv2.resize(small, (240, 160), interpolation=cv2.INTER_CUBIC) * level, 0, 255).astype(np.uint8)


class TempFolder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def patch(self, target, **kwargs):
        patcher = mock.patch(target, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()


class RunTests(TempFolder):
    """A whole run through the window on tiny photos, with chosen steps made to fail."""

    def setUp(self):
        super().setUp()
        self.patch("ui.main_window.check_bracket", return_value={"verdict": "ok", "reasons": [], "metrics": {}})
        self.patch("ui.main_window.classify_scene", return_value=("other", 1.0))
        self.patch("ui.main_window.is_exterior", return_value=(False, 1.0))
        self.sky = self.patch("ui.main_window.aeroswap.sky_step",
                              return_value=SimpleNamespace(applied=False, reason="interior"))
        self.web = self.patch("ui.main_window.datashield.web_step", return_value=SimpleNamespace(exif_copied=True))
        self.tone = self.patch("ui.main_window.tonesync.tone_step", side_effect=lambda items, web_export: {
            item["name"]: ("skipped", "group", None) for item in items})
        self.patch("core.scheduler.DEFAULT_DB", new=self.dir / "jobs.db")
        self.window = MainWindow()
        self.addCleanup(self.window.close)

    def wait(self):
        w, deadline = self.window, time.monotonic() + 60
        while (w._busy or w._thread is not None or w._checks_left) and time.monotonic() < deadline:
            app.processEvents()
        self.assertFalse(w._busy or w._checks_left)

    def scan(self, brackets):
        for n in range(brackets * 3):
            imwrite_any(self.dir / f"f{n:02}.jpg", photo((0.5, 1.0, 1.5)[n % 3]))
        self.window.set_input(self.dir)
        self.wait()
        self.window.align.setChecked(False)
        self.window.straighten.setChecked(False)

    def process(self):
        self.window._ignore_clicks_until = 0.0      # not the second click of a double-click
        self.window.process_or_cancel()
        self.wait()
        return [self.state(i) for i in range(len(self.window.bracket_items))]

    def state(self, i):
        item = self.window.bracket_items[i]
        return self.window.list.itemDelegate()._parse(self.window.list.indexFromItem(item))["state"]

    def jobs(self):
        with closing(scheduler.connect(scheduler.DEFAULT_DB)) as conn:
            return conn.execute("SELECT * FROM jobs ORDER BY job_id").fetchall()

    def cancel_after_one(self):
        self.scan(3)
        self.window.use_output_folder(str(self.dir / "custom"))
        self.window.contrast.setValue(210)
        self.window.tone_sync.setChecked(True)
        self.window.sky_gallery.setCurrentRow(3)
        self.window.lighting.setValue(68)

        def stop(*args, **kwargs):
            self.window._worker.cancel()
            return self.sky.return_value
        self.sky.side_effect = stop
        self.assertEqual(self.process(), ["done", "ready", "ready"])
        self.sky.side_effect = None
        self.assertIn("You can resume later", self.window.toast._text)
        rows = self.jobs()
        self.assertEqual([r["status"] for r in rows], ["complete", "pending", "pending"])
        return rows

    def test_row_says_why_an_outdoor_sky_was_kept(self):
        self.sky.return_value = SimpleNamespace(
            applied=False, reason="mask is unsure around trees (51% of the sky area)")
        self.scan(1)
        self.assertEqual(self.process(), ["done"])
        self.assertIn(" · sky kept: mask unsure around trees (51%)", self.window.bracket_items[0].text())

    def reopen(self, choice):
        self.window.close()
        self.window = MainWindow()
        self.addCleanup(self.window.close)
        with mock.patch.object(self.window, "ask_resume", return_value=choice) as prompt:
            self.window.set_input(self.dir)
            self.wait()
        prompt.assert_called_once()
        self.assertEqual(prompt.call_args.args[0].done, {0})
        self.assertEqual([self.state(i) for i in range(3)], ["done"] * 3)
        self.assertEqual(self.window.progress.value(), 3)

    def test_resume_after_cancel_uses_original_settings_and_finished_rows(self):
        rows = self.cancel_after_one()
        first = Path(rows[0]["output_path"])
        before = first.stat().st_mtime_ns
        self.reopen("resume")
        self.assertEqual(first.stat().st_mtime_ns, before)
        self.assertEqual(self.sky.call_count, 3)
        self.assertEqual(self.sky.call_args.kwargs["sky_path"].name, "04-Dramatic-Sunset.png")
        self.assertEqual(self.sky.call_args.kwargs["strength"], .68)
        self.assertEqual(self.window.lighting.value(), 68)
        self.assertFalse(self.window.align.isChecked())
        self.assertEqual(self.window.post_settings(), (2.1, 1.1))
        self.assertEqual(self.window.output_dir, first.parent)
        self.assertEqual([item["index"] for item in self.tone.call_args.args[0]], [0, 1, 2])
        self.assertEqual([r["status"] for r in self.jobs()], ["complete"] * 3)

    def test_resume_after_stop_continues_without_a_scan_or_a_question(self):
        rows = self.cancel_after_one()
        w, first = self.window, Path(rows[0]["output_path"])
        made = first.stat().st_mtime_ns
        self.assertEqual(w.process_button.text(), "Resume")
        with mock.patch.object(w, "scan") as scan, mock.patch.object(w, "ask_resume") as ask:
            self.assertEqual(self.process(), ["done"] * 3)
        scan.assert_not_called()
        ask.assert_not_called()
        self.assertEqual((first.stat().st_mtime_ns, self.sky.call_count), (made, 3))
        self.assertEqual([r["status"] for r in self.jobs()], ["complete"] * 3)
        self.assertEqual(w.process_button.text(), "Process again")

    def test_a_reopened_shoot_shows_the_photo_in_straighten_and_colour(self):
        self.scan(1)
        self.process()
        self.window.close()
        self.window = w = MainWindow()
        self.addCleanup(w.close)
        w.set_input(self.dir)
        self.wait()
        deadline = time.monotonic() + 30
        while w._preview_thread is not None and time.monotonic() < deadline:
            app.processEvents()
        for step in ("straighten", "colour"):
            w.pick_step(step)
            self.assertIsNotNone(w.before_pane.frame())
            self.assertEqual(w.after_column.isHidden(), step == "straighten")       # off in this run: one picture
            self.assertNotIn("No preview", w.strip.cells[step].told.result)
        self.assertEqual((w.before_caption.text(), w.after_caption.text()), ("Before", "After"))
        w.pick_step("merge")
        self.assertIsNotNone(w.after_pane.frame())

    def test_resume_after_crash_retries_running_even_if_output_exists(self):
        rows = self.cancel_after_one()
        with closing(scheduler.connect(scheduler.DEFAULT_DB)) as conn:
            scheduler.set_status(conn, rows[1]["job_id"], "running")
        stale = Path(rows[1]["output_path"])
        stale.write_bytes(b"interrupted")
        self.reopen("resume")
        self.assertTrue(stale.read_bytes().startswith(b"\xff\xd8"))
        with closing(scheduler.connect(scheduler.DEFAULT_DB)) as conn:
            states = conn.execute("SELECT new_status FROM runs WHERE job_id=? ORDER BY run_id",
                                  (rows[1]["job_id"],)).fetchall()
        self.assertEqual([r[0] for r in states], ["pending", "running", "pending", "running", "complete"])

    def test_start_over_resets_same_ids_and_processes_every_bracket(self):
        rows = self.cancel_after_one()
        self.reopen("restart")
        new = self.jobs()
        self.assertEqual([r["job_id"] for r in rows], [r["job_id"] for r in new])
        self.assertEqual([r["status"] for r in new], ["complete"] * 3)
        self.assertEqual(self.sky.call_count, 4)
        # The last run's settings and folder were put in the window before the question was asked.
        settings = json.loads(new[0]["settings"])
        self.assertEqual((settings["align"], settings["clahe_clip"], settings["lighting"]), (False, 2.1, .68))
        self.assertEqual(settings["sky_preset"], "04-Dramatic-Sunset.png")
        self.assertEqual({Path(r["output_path"]).parent.name for r in new}, {"custom"})

    def test_start_over_uses_what_is_in_the_window_now(self):
        self.cancel_after_one()
        self.window.use_output_folder(str(self.dir / "second"))
        self.window.edit_batch_values()                             # not only the finished bracket's
        self.window.contrast.setValue(180)
        self.window.lighting.setValue(25)
        with mock.patch.object(self.window, "ask_resume", return_value="restart"):
            self.window.scan()                                      # asks again
            self.wait()
        self.assertEqual([self.state(i) for i in range(3)], ["done"] * 3)
        for row in self.jobs():
            settings = json.loads(row["settings"])
            self.assertEqual((settings["clahe_clip"], settings["lighting"]), (1.8, .25))
            self.assertEqual(Path(row["output_path"]).parent.name, "second")
            self.assertTrue(Path(row["output_path"]).is_file())

    def settle(self):
        """wait(), also for the slider and sky threads."""
        w, deadline = self.window, time.monotonic() + 60
        while (w._busy or w._thread or w._post_thread or w._sky_thread or w._post_queue) and time.monotonic() < deadline:
            app.processEvents()
        self.assertFalse(w._busy or w._post_thread or w._sky_thread or w._post_queue)

    def low_memory(self, answers):
        """Free memory as the guard sees it, one answer per question: True for plenty. Waits are cut short."""
        self.patch("ui.main_window.MEMORY_WAIT_S", new=0.01)
        return self.patch("core.memory_guard.free_mb",
                          side_effect=[10000 if ok else memory_guard.RESERVE_MB for ok in answers])

    def test_short_memory_dip_is_waited_out(self):
        self.scan(3)
        guard = self.low_memory([True, False, False, False, True, True])       # the third retry fits
        self.assertEqual(self.process(), ["done"] * 3)
        self.assertEqual(guard.call_count, 6)
        self.assertTrue(self.window.toast._text.startswith("3 photos processed"))

    def test_lasting_low_memory_pauses_the_run_and_resume_finishes_it(self):
        self.scan(3)
        guard = self.low_memory([True] + [False] * 4 + [True, True])
        self.assertEqual(self.process(), ["done", "ready", "ready"])
        self.assertEqual(guard.call_count, 5)                       # one try and three retries, no more
        self.assertIn("Not enough free memory: close other apps, then press Resume", self.window.toast._text)
        self.assertIn("2 still to do", self.window.status.text())
        self.assertEqual(self.window.process_button.text(), "Resume")
        self.assertTrue(self.window.process_button.isEnabled())
        self.assertEqual([r["status"] for r in self.jobs()], ["complete", "pending", "pending"])
        first = Path(self.jobs()[0]["output_path"]).stat().st_mtime_ns
        with mock.patch.object(self.window, "ask_resume") as prompt:
            self.assertEqual(self.process(), ["done"] * 3)          # the same button, now Resume
        prompt.assert_not_called()
        self.assertEqual(Path(self.jobs()[0]["output_path"]).stat().st_mtime_ns, first)
        self.assertEqual(self.window.process_button.text(), "Process again")

    def test_cancel_works_while_waiting_for_memory(self):
        self.scan(2)
        self.low_memory([False])
        self.patch("ui.main_window.MEMORY_WAIT_S", new=60)
        self.window._ignore_clicks_until = 0.0
        self.window.process_or_cancel()
        deadline = time.monotonic() + 30
        while "low memory" not in self.window._pipeline.get(0, new_pipeline_record(None))["steps"]["memory"]["note"]:
            app.processEvents()
            self.assertLess(time.monotonic(), deadline)
        self.window._ignore_clicks_until = 0.0
        self.window.process_or_cancel()
        self.wait()
        self.assertEqual([self.state(i) for i in range(2)], ["ready", "ready"])
        self.assertEqual([r["status"] for r in self.jobs()], ["pending", "pending"])
        self.assertIn("You can resume later", self.window.toast._text)

    def test_failed_slider_change_keeps_the_finished_photo_and_row(self):
        self.scan(1)
        self.assertEqual(self.process(), ["done"])
        w, out = self.window, self.window.results[0][1]
        before, row, steps = out.read_bytes(), w.bracket_items[0].text(), w._pipeline[0]

        def move_slider():
            w.list.setCurrentItem(w.bracket_items[0])
            w.contrast.setValue(250)
            w._post_timer.stop()
            w.run_post_queue()
            self.settle()
            self.assertEqual(self.state(0), "done")
            self.assertEqual(out.read_bytes(), before)
            self.assertEqual(w.bracket_items[0].text(), f"{row} · adjustment not applied: low memory")
            self.assertIn("adjustment not applied: low memory", w.toast._text)
            self.assertIn(0, w.results)
            self.assertIs(w._pipeline[0], steps)
            self.assertEqual(w.post_settings(0), (1.5, 1.1))            # the slider shows what the photo has

        with mock.patch("ui.main_window.enhance_and_save", side_effect=MemoryError):    # copy still cached
            move_slider()
        w._fused_cache.clear()                                                         # has to be fused again
        self.low_memory([False] * 4)
        move_slider()

    def test_slider_on_an_uncached_photo_updates_its_row_and_leaves_the_step_alone(self):
        self.scan(1)
        self.assertEqual(self.process(), ["done"])
        w, seen = self.window, []
        w._fused_cache.clear()
        w.pick_step("straighten")
        w.list.setCurrentItem(w.bracket_items[0])
        w.contrast.setValue(250)
        w._post_timer.stop()
        real = self.sky.return_value
        self.sky.side_effect = lambda *a, **k: seen.append((w.bracket_items[0].text(), w._step)) or real
        w.run_post_queue()
        self.settle()
        self.assertEqual(len(seen), 1)
        self.assertTrue(seen[0][0].endswith(" · Updating…"), seen)
        self.assertEqual((seen[0][1], w._step), ("straighten", "straighten"))
        self.assertEqual(self.state(0), "done")
        self.assertNotIn("Updating", w.bracket_items[0].text())

    def test_parent_folder_offers_the_folders_that_have_photos(self):
        for name, count in (("raw", 6), ("notes", 0)):
            (self.dir / name).mkdir()
            for n in range(count):
                imwrite_any(self.dir / name / f"f{n}.jpg", photo())
        imwrite_any(self.dir / "raw" / "f0_fused.jpg", photo())         # our own output: not a photo to open
        w = self.window
        w.set_input(self.dir)
        self.wait()
        self.assertEqual(w.subfolder_label.text(), "No photos here. Found 6 in: raw. Open that folder?")
        self.assertFalse(w.subfolder_box.isHidden())
        self.assertEqual([b.text() for b in w.subfolder_buttons], ["Open raw"])
        self.assertEqual(w.list.count(), 0)
        w.subfolder_buttons[0].click()
        self.wait()
        self.assertEqual((w.input_dir, len(w.brackets)), (self.dir / "raw", 2))
        self.assertTrue(w.subfolder_box.isHidden())

    def test_several_subfolders_get_a_button_each_most_photos_first(self):
        for name, count in (("a", 1), ("b", 3)):
            (self.dir / name).mkdir()
            for n in range(count):
                (self.dir / name / f"f{n}.dng").write_bytes(b"")
                (self.dir / name / f"f{n}.jpg").write_bytes(b"")        # the RAW's own JPEG: same photo
        self.window.set_input(self.dir)
        self.wait()
        self.assertEqual(self.window.subfolder_label.text(),
                         "No photos here. Found 3 in: b, 1 in: a. Open one of them?")
        self.assertEqual([b.text() for b in self.window.subfolder_buttons], ["Open b", "Open a"])

    def test_label_sky_and_tone_share_one_answer_from_before_contrast(self):
        seen = []

        def outdoors(image, db_path=None):
            seen.append(image.copy())
            return True, 0.9
        self.patch("ui.main_window.is_exterior", side_effect=outdoors)
        self.patch("ui.main_window.classify_scene", return_value=("exterior", 0.9))
        asked_again = self.patch("ui.main_window.aeroswap.scene_verdict", return_value=False)
        self.scan(1)
        merged = []
        from ui.main_window import enhance_and_save
        self.patch("ui.main_window.enhance_and_save",
                   side_effect=lambda image, *a: merged.append(image.copy()) or enhance_and_save(image, *a))
        self.process()
        self.assertEqual(len(seen), 1)
        np.testing.assert_array_equal(seen[0][:, :, ::-1], merged[0])
        self.assertIs(self.sky.call_args.args[2], True)
        self.assertEqual(json.loads(self.jobs()[0]["settings"])["group"], "exterior")
        self.window.list.setCurrentItem(self.window.bracket_items[0])
        self.window.contrast.setValue(300)
        self.window._post_timer.stop()
        self.window.run_post_queue()
        self.settle()
        self.assertEqual(self.sky.call_count, 2)
        self.assertIs(self.sky.call_args.args[2], True)             # the slider did not change the decision
        asked_again.assert_not_called()

    def test_scene_correction_updates_pipeline_and_brings_the_sky_back(self):
        def sky(rgb, out, exterior, **_options):
            if exterior is not True:
                return SimpleNamespace(applied=False, reason="SceneSense is confident this is an interior")
            nosky = aeroswap.nosky_path(out)
            nosky.parent.mkdir(exist_ok=True)
            os.replace(out, nosky)
            imwrite_any(out, np.full_like(rgb, 200))
            return SimpleNamespace(applied=True, image=np.full_like(rgb, 200), reason=None)
        self.sky.side_effect = sky

        def classify(image, source, db_path):
            scenesense._log_row(db_path, "classify_scene", "exterior", 0.9, image, {}, source)
            return "exterior", 0.9
        self.patch("ui.main_window.classify_scene", side_effect=classify)
        self.patch("ui.main_window.is_exterior", return_value=(True, 0.9))
        self.scan(1)
        self.process()
        w, out = self.window, self.window.results[0][1]
        steps = lambda: {s: (e["status"], e["note"]) for s, e in w._pipeline[0]["steps"].items()}
        with_sky = out.read_bytes()
        with mock.patch("ui.main_window.classify_scene", side_effect=AssertionError), \
             mock.patch("ui.main_window.fuse_to_image", side_effect=AssertionError):      # no full reprocess
            w.correct_scene(0, "kitchen")
            self.settle()
            self.assertNotEqual(out.read_bytes(), with_sky)
            self.assertEqual(steps()["scene"], ("done", "kitchen · corrected"))
            self.assertEqual(steps()["sky"], ("done", "kept: interior"))
            plain = out.read_bytes()
            webs = self.web.call_count
            w.correct_scene(0, "exterior")
            self.settle()
        self.assertEqual(out.read_bytes(), with_sky)
        self.assertEqual(aeroswap.nosky_path(out).read_bytes(), plain)
        self.assertEqual(steps()["scene"], ("done", "exterior · corrected"))
        self.assertIn("sky replaced", steps()["sky"][1])
        self.assertEqual(self.web.call_count, webs + 1)
        self.assertIn(" · sky replaced", w.bracket_items[0].text())
        self.assertEqual(self.state(0), "done")

    def test_failed_rename_keeps_previous_jpeg_and_records_failure(self):
        self.scan(1)
        out = self.dir / "fused" / "f00_fused.jpg"
        out.parent.mkdir(exist_ok=True)
        out.write_bytes(b"previous")
        with mock.patch("core.image_io.os.replace", side_effect=FULL):
            self.assertEqual(self.process(), ["failed"])
        self.assertEqual(out.read_bytes(), b"previous")
        self.assertEqual(self.jobs()[0]["status"], "failed")
        self.assertEqual(list(out.parent.glob("*.tmp")), [])

    def test_mixed_shoot_single_skips_fusion_and_uses_output_steps(self):
        imwrite_any(self.dir / "solo.jpg", photo())
        self.scan(1)
        w = self.window
        self.assertEqual([len(b) for b in w.brackets], [3, 1])
        w.straighten.setChecked(True)
        with mock.patch("processing.single_image.correct_perspective_with_diagnostics",
                        side_effect=lambda image, focal: (image, {"applied": False, "reason": "straight"})) as correct, \
             mock.patch("cv2.createMergeMertens", wraps=cv2.createMergeMertens) as merge:
            self.assertEqual(self.process(), ["done", "done"])
        self.assertEqual(merge.call_count, 2)       # the bracket, and its small copy for finding lines
        self.assertEqual(correct.call_count, 1)
        self.assertEqual(self.sky.call_count, 2)
        self.assertEqual(self.web.call_count, 2)
        self.assertTrue(w.results[1][1].is_file())
        self.assertEqual(w.selected_index(), 1)

    def test_failed_sky_or_web_step_turns_the_row_amber_and_is_counted(self):
        self.scan(3)
        fine = self.sky.return_value
        self.sky.side_effect = [fine, RuntimeError("CUDA error"), fine]
        ok = self.web.return_value
        self.web.side_effect = [ok, ok, RuntimeError("cjpeg failed")]
        self.assertEqual(self.process(), ["done", "problem", "problem"])
        self.assertEqual(self.window.status.text(), f"Saved in {self.window.output_dir}")     # not what the pop-up says
        self.assertTrue(self.window.toast._text.startswith("3 finished, 2 need a look"))
        self.assertIn("sky replacement failed", self.window.bracket_items[1].text())
        self.assertNotIn("CUDA", self.window.bracket_items[1].text())
        self.sky.side_effect = self.web.side_effect = None
        self.assertEqual(self.process(), ["done"] * 3)          # the next run starts with a clean count
        self.assertTrue(self.window.toast._text.startswith("3 photos processed"))

    def test_failed_tone_step_is_a_problem_on_every_bracket(self):
        self.scan(2)
        self.window.tone_sync.setChecked(True)
        self.tone.side_effect = RuntimeError("x")
        self.assertEqual(self.process(), ["problem", "problem"])
        self.assertIn("2 finished, 2 need a look", self.window.toast._text)

    def test_low_memory_desktop_matches_whole_within_tiled_tolerance(self):
        from processing import lumamerge

        self.addCleanup(cv2.setNumThreads, cv2.getNumThreads())
        cv2.setNumThreads(1)
        scene = cv2.resize(photo(), (1200, 900), interpolation=cv2.INTER_CUBIC)
        scene[100:400, 500:850] = [240, 230, 200]
        for n, level in enumerate((0.5, 1., 1.5)):
            frame = np.clip(scene * level, 0, 255).astype(np.uint8)
            imwrite_any(self.dir / f"f{n}.jpg", frame)
        self.window.set_input(self.dir)
        self.wait()
        self.window.straighten.setChecked(False)
        free = self.patch("core.memory_guard.free_mb", return_value=10000)
        self.assertEqual(self.process(), ["done"])
        output = self.window.results[0][1]
        whole = cv2.imread(str(output))
        free.return_value = memory_guard.RESERVE_MB + 180
        align = self.patch("processing.lumamerge.align_frames", wraps=lumamerge.align_frames)
        deghost = self.patch("processing.lumamerge.remove_ghosts", wraps=lumamerge.remove_ghosts)
        merge = self.patch("core.scheduler.mertens", wraps=scheduler.mertens)
        self.assertEqual(self.process(), ["done"])
        align.assert_called_once()
        deghost.assert_called_once()
        merge.assert_called_once()
        self.assertGreaterEqual(merge.call_args.args[1], 2 * scheduler.OVERLAP)
        self.assertIn(memory_guard.TILED_NOTE, self.window.bracket_items[0].text())
        tiled = cv2.imread(str(output))
        self.assertEqual(tiled.shape, whole.shape)
        # Same level tolerances as test_tiled_fusion, here after enhancement and JPEG encoding.
        diff = cv2.absdiff(tiled, whole)
        self.assertLess(float(diff.mean()), 8.)
        self.assertLess(float(np.percentile(diff, 95)), 20.)

    def test_a_failed_bracket_does_not_stop_the_run(self):
        self.scan(3)
        from ui.main_window import fuse_to_image
        damaged = ValueError("could not read f03.jpg")
        self.patch("ui.main_window.fuse_to_image",
                   side_effect=lambda bracket, *a, **k: fuse_to_image(bracket, *a, **k)
                   if bracket[0]["path"].stem != "f03" else (_ for _ in ()).throw(damaged))
        self.assertEqual(self.process(), ["done", "failed", "done"])
        self.assertIn("2 finished, 1 failed", self.window.toast._text)
        self.assertIn(messages.plain_error(damaged), self.window.bracket_items[1].text())
        self.assertEqual(self.jobs()[1]["error"], messages.plain_error(damaged))

    def test_write_error_stops_the_run_with_one_reason(self):
        self.scan(3)
        real = write_image
        calls = iter([None, FULL])

        def write(*args):
            if next(calls):
                raise FULL
            real(*args)
        self.window.tone_sync.setChecked(True)
        writer = self.patch("core.prototype.write_image", side_effect=write)
        self.assertEqual(self.process(), ["done", "failed", "ready"])
        self.assertEqual(writer.call_count, 2)                  # the third bracket was never tried
        self.assertIn("Stopped: The output disk is full.", self.window.toast._text)
        self.assertIn("1 finished, 1 failed, 1 not processed", self.window.toast._text)
        self.assertIn("not processed", self.window.bracket_items[2].text())
        self.tone.assert_not_called()

    def test_write_error_in_an_optional_step_stops_the_run_but_keeps_the_photo(self):
        self.scan(2)
        self.web.side_effect = FULL
        self.assertEqual(self.process(), ["problem", "ready"])
        self.assertTrue((self.dir / "fused" / "f00_fused.jpg").exists())

    def test_nothing_processed_gives_the_reason(self):
        self.scan(2)
        self.patch("core.prototype.write_image", side_effect=FULL)
        self.process()
        self.assertEqual(self.window.toast._text, f"Nothing was processed: {messages.plain_error(FULL)}")
        self.assertEqual(self.window.status.text(), "")

    def test_unusable_output_folder_stops_before_any_bracket(self):
        self.scan(2)
        self.assertEqual(self.process(), ["done", "done"])
        before = (self.dir / "fused" / "f00_fused.jpg").stat().st_mtime_ns
        usage = self.patch("core.preflight.shutil.disk_usage", return_value=SimpleNamespace(free=2**20))
        self.patch("ui.main_window.bracket_bytes", return_value=2**30)
        self.assertEqual(self.process(), ["done", "done"])      # the earlier results stay on screen
        usage.assert_called()
        self.assertEqual(len(self.window.results), 2)
        self.assertIn("Nothing was processed: Not enough free space", self.window.toast._text)
        self.assertEqual((self.dir / "fused" / "f00_fused.jpg").stat().st_mtime_ns, before)

    def test_unsupported_files_get_one_row(self):
        for name in ("a.CR3", "b.cr3", "c.cr3"):
            (self.dir / name).write_bytes(b"x")
        self.scan(1)
        rows = [self.window.list.item(i).text() for i in range(self.window.list.count())]
        self.assertEqual([r for r in rows if "not supported" in r],
                         ["⚠ 3 files skipped: format not supported yet (.cr3)"])
        self.assertEqual(len(self.window.brackets), 1)

    def test_empty_folder_says_what_was_looked_for_and_hides_the_count(self):
        self.scan(0)
        self.assertEqual(self.window.list.item(0).text(), "⚠ No RAW, TIFF or JPEG photos found")
        self.assertEqual(self.window.progress_label.text(), "")


class BeforePaneSizeTests(unittest.TestCase):
    def test_portrait_raw_reports_its_upright_size(self):
        from ui.main_window import load_before_image
        for flip, size in ((0, (4080, 3072)), (3, (4080, 3072)), (5, (3072, 4080)), (6, (3072, 4080))):
            raw = mock.MagicMock()
            raw.__enter__.return_value = raw
            raw.sizes = SimpleNamespace(flip=flip, iwidth=4080, iheight=3072)
            with mock.patch("ui.main_window.rawpy.imread", return_value=raw):
                self.assertEqual(load_before_image(Path("a.dng"))[1], size)

    def test_perspective_is_only_blamed_when_the_photo_was_straightened(self):
        from ui.main_window import describe_sizes
        sizes = (0, (3072, 4080), (2900, 3900), False)
        self.assertIn("(cropped by perspective correction)", describe_sizes(*sizes, True))
        self.assertIn("(cropped to the area every frame shows)", describe_sizes(*sizes, False))
        self.assertTrue(describe_sizes(*sizes).endswith("(cropped)"))                # not known
        self.assertNotIn("cropped", describe_sizes(0, (3072, 4080), (3072, 4080), False, True))


class RedirectedOutputTests(unittest.TestCase):
    def test_warning_sign_can_be_printed_to_a_file(self):
        code = ("import sys; from unittest import mock; from core import scheduler\n"
                "with mock.patch('argparse.ArgumentParser.parse_args', side_effect=SystemExit):\n"
                "    try: scheduler.main()\n"
                "    except SystemExit: pass\n"
                "print('⚠ repeated exposure')")
        env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, env=env,
                              cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(done.returncode, 0, done.stderr.decode("utf-8", "replace"))
        self.assertIn("⚠ repeated exposure", done.stdout.decode("utf-8"))


class PreflightTests(TempFolder):
    def test_good_folder_is_created_and_left_empty(self):
        out = self.dir / URDU / "out"
        preflight.check_output(out, 1000)
        self.assertEqual(list(out.iterdir()), [])

    def test_folder_that_refuses_files_is_caught(self):
        with mock.patch.object(Path, "write_bytes", side_effect=PermissionError(errno.EACCES, "denied")):
            with self.assertRaises(WriteError) as caught:
                preflight.check_output(self.dir, 0)
        self.assertIn("can't be saved in the output folder", messages.plain_error(caught.exception))

    def test_file_in_the_way_is_caught(self):
        (self.dir / "out").write_bytes(b"x")
        with self.assertRaises(WriteError):
            preflight.check_output(self.dir / "out", 0)

    def test_too_little_space_gives_the_numbers(self):
        with mock.patch("core.preflight.shutil.disk_usage", return_value=SimpleNamespace(free=300 * 2**20)):
            preflight.check_output(self.dir, 150 * 2**20)
            with self.assertRaisesRegex(preflight.NotEnoughSpace, "needs about 350 MB and 300 MB is free"):
                preflight.check_output(self.dir, 250 * 2**20)

    def test_estimate_covers_the_files_really_written(self):
        noise = np.random.default_rng(1).normal(128, 12, (800, 1200, 3)).clip(0, 255).astype(np.uint8)
        path = self.dir / "a.jpg"
        imwrite_any(path, noise, [cv2.IMWRITE_JPEG_QUALITY, 95])     # noisier than a real photo
        self.assertGreater(preflight.bracket_bytes([{"path": path}], 1, False, False), path.stat().st_size)

    def test_worker_counts_the_copies_and_takes_off_old_files(self):
        paths = [self.dir / f"{n}.jpg" for n in range(3)]
        for path in paths:
            imwrite_any(path, photo())
        worker = FuseWorker([[{"path": p} for p in paths]], self.dir / "out", FuseSettings(False, False, False),
                            1.5, 1.1, replace_sky=True, web_export=False, tone_sync=True)
        self.assertEqual(worker.space_needed(), 3 * 240 * 160)
        (self.dir / "out").mkdir()
        (self.dir / "out" / "0_fused.jpg").write_bytes(b"x" * 1000)
        self.assertEqual(worker.space_needed(), 3 * 240 * 160 - 1000)


class MessageTests(unittest.TestCase):
    def test_technical_errors_become_plain_sentences(self):
        in_use = WriteError(errno.EACCES, "denied", "a.jpg")
        in_use.winerror = 32
        for error, expected in (
                (FULL, "disk is full"), (in_use, "open in another program"),
                (WriteError(errno.ENOENT, "No such file", "Z:\\a"), "can't be reached"),
                (FileNotFoundError(errno.ENOENT, "No such file", "a"), "can't be found"),
                (MemoryError(), "free memory"), (ValueError("OpenCV could not read the file"), "can't be read"),
                (RuntimeError("mat1 and mat2 shapes"), "unexpected"),
                (ValueError("operands could not be broadcast together"), "unexpected"),
                (memory_guard.NotEnoughMemory("Not enough free memory: 2 GB."), "Not enough free memory: 2 GB.")):
            with self.subTest(error=error):
                text = messages.plain_error(error)
                self.assertIn(expected, text)
                for word in JARGON:
                    self.assertNotIn(word, text)

    def test_warnings_lose_their_jargon(self):
        for text in (f"{NO_EXIF_WARNING}, 3 frames per bracket",
                     "⚠ 1 of 3 frames changed too much to de-ghost: check for ghosts",
                     "incomplete bracket skipped (2 of at least 3): a.jpg, b.jpg"):
            plain = messages.plain_warning(text)
            self.assertNotEqual(plain, text)
            for word in JARGON:
                self.assertNotIn(word, plain)

    def test_summary_counts(self):
        self.assertEqual(messages.run_summary(10, 2, 1), "10 finished, 2 need a look, 1 failed")
        self.assertEqual(messages.run_summary(5, 1), "5 finished, 1 needs a look")

    def test_a_failed_optional_step_is_only_red_on_that_step(self):
        record = new_pipeline_record(0.0)
        for step in ("merge", "enhance"):
            update_pipeline_record(record, step, "done", "ok", 1.0)
        update_pipeline_record(record, "sky", "failed", "x", 1.0)
        photo = Photo(steps=record["steps"])
        self.assertEqual((tell("sky", photo).status, tell("sky", photo).result), ("failed", "Failed: x"))
        self.assertEqual(tell("colour", photo).status, "done")


class UnsupportedTests(TempFolder):
    def test_wording(self):
        self.assertIsNone(unsupported_warning(self.dir))
        (self.dir / "a.RAF").write_bytes(b"")
        self.assertEqual(unsupported_warning(self.dir), "1 file skipped: format not supported yet (.raf)")
        for name in ("b.heic", "c.rw2", "d.txt", "e.jpg"):
            (self.dir / name).write_bytes(b"")
        self.assertEqual(unsupported_warning(self.dir),
                         "3 files skipped: format not supported yet (.heic, .raf, .rw2)")


class UrduMetadataTests(TempFolder):
    def setUp(self):
        super().setUp()
        self.urdu = self.dir / URDU
        self.urdu.mkdir()
        self.source = self.urdu / "کمرہ.jpg"
        plain = self.dir / "source.jpg"
        imwrite_any(plain, photo())
        if EXIFTOOL:
            subprocess.run([EXIFTOOL, "-q", "-overwrite_original", "-Make=TestCam", "-GPSLatitude=51.5",
                            "-GPSLatitudeRef=N", str(plain)], check=True)
        shutil.copyfile(plain, self.source)

    def export(self):
        return datashield.web_step(photo(), self.source, self.urdu / "گھر_fused.jpg")

    def make(self, path):
        copy = self.dir / "read_back.jpg"
        shutil.copyfile(path, copy)
        return subprocess.run([EXIFTOOL, "-s", "-s", "-s", "-Make", str(copy)], capture_output=True,
                              text=True).stdout.strip()

    @unittest.skipUnless(EXIFTOOL, "ExifTool not installed")
    def test_camera_details_are_kept_location_is_not(self):
        result = self.export()
        self.assertTrue(result.exif_copied)
        self.assertEqual(self.make(result.path), "TestCam")
        self.assertEqual(datashield.location_data(result.path), [])
        self.assertEqual([p.name for p in result.path.parent.iterdir()], [result.path.name])   # nothing left over

    @unittest.skipUnless(EXIFTOOL, "ExifTool not installed")
    def test_second_folder_is_used_when_the_temp_path_is_not_ascii_and_removed_after(self):
        second = self.dir / "EstateLensTmp"
        with mock.patch.object(datashield, "_temp_roots", return_value=[self.urdu, second]):
            result = self.export()
        self.assertTrue(result.exif_copied)
        self.assertEqual(self.make(result.path), "TestCam")
        self.assertFalse(second.exists())

    @unittest.skipUnless(EXIFTOOL, "ExifTool not installed")
    def test_no_ascii_folder_saves_without_metadata(self):
        blocked = self.dir / "file"
        blocked.write_bytes(b"x")                                 # a folder can't be made inside a file
        with mock.patch.object(datashield, "_temp_roots", return_value=[self.urdu, blocked]):
            result = self.export()
        self.assertFalse(result.exif_copied)
        self.assertTrue(result.path.exists())

    def test_metadata_trouble_never_fails_the_export(self):
        with mock.patch("processing.datashield.shutil.which", side_effect={"exiftool": "exiftool"}.get), \
                mock.patch("processing.datashield.subprocess.run", side_effect=OSError("cannot start")):
            result = self.export()
        self.assertFalse(result.exif_copied)
        self.assertIsNotNone(cv2.imdecode(np.fromfile(str(result.path), np.uint8), cv2.IMREAD_COLOR))

    def test_drive_root_folder_is_the_second_choice(self):
        self.assertEqual(datashield._temp_roots()[1].name, "EstateLensTmp")


if __name__ == "__main__":
    unittest.main()
