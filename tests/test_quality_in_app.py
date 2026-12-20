"""The quality gate in the app: damaged files, missing exposures, rejected brackets."""

import os
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from core import prototype
from core.image_io import imwrite_any
from core.prototype import find_frames, group_brackets, jpeg_is_truncated
from processing import quality_gate as gate
from ui.main_window import MainWindow
from ui.widgets import QUALITY_ROLE

app = QApplication.instance() or QApplication([])


def photo(level=1.0):
    noise = np.random.default_rng(0).integers(60, 160, (160, 240, 3)).astype(np.float32)
    return np.clip(noise * level, 0, 255).astype(np.uint8)


def names(brackets):
    return [[f["path"].stem for f in b] for b in brackets]


class TempFolder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def photos(self, start, count):
        for k in range(count):
            imwrite_any(self.dir / f"f{start + k:02}.jpg", photo((0.5, 1.0, 1.5)[k % 3]))


class DamagedFileTests(TempFolder):
    def test_each_damaged_file_is_found_and_named(self):
        self.photos(0, 3)
        (self.dir / "f01.jpg").write_bytes(b"not a photo" * 99)
        cut = self.dir / "cut.jpg"
        imwrite_any(cut, photo())
        cut.write_bytes(cut.read_bytes()[:-3000])
        (self.dir / "bad.dng").write_bytes(b"not a photo" * 99)
        (self.dir / "empty.tif").write_bytes(b"")
        bad = {f["path"].name: f["damage"] for f in find_frames(self.dir) if f["damage"]}
        self.assertEqual(bad, {"f01.jpg": "can't be read", "cut.jpg": "is cut off",
                               "bad.dng": "can't be read", "empty.tif": "can't be read"})

    def test_phone_jpeg_with_data_after_the_picture_is_not_cut_off(self):
        data = cv2.imencode(".jpg", photo())[1].tobytes()
        self.assertFalse(jpeg_is_truncated(data + b"video" * 5000))
        thumbnail = b"\xff\xe1\x00\x06\xff\xd8\xff\xd9"          # a complete small JPEG in the header
        self.assertTrue(jpeg_is_truncated(data[:2] + thumbnail + data[2:-2000]))

    def test_damaged_file_does_not_switch_a_shoot_to_filename_grouping(self):
        self.photos(0, 3)
        (self.dir / "a_bad.jpg").write_bytes(b"x")
        with mock.patch.object(prototype, "read_exif", return_value=(datetime(2026, 12, 1, 10), 0.01, 2.0, 100.0)):
            frames = find_frames(self.dir)
        for frame, exposure in zip((f for f in frames if not f["damage"]), (0.01, 0.04, 0.16)):
            frame["exposure"] = exposure
        brackets, warnings = group_brackets(frames, frames_per_bracket=2)
        self.assertEqual(names(brackets), [["f00", "f01", "f02"]])     # by time, not in twos by name
        self.assertEqual(warnings, ["Damaged photo left out: a_bad.jpg can't be read"])

    def test_without_timestamps_later_brackets_do_not_shift(self):
        self.photos(0, 9)
        (self.dir / "f01.jpg").write_bytes(b"x")
        brackets, warnings = group_brackets(find_frames(self.dir))
        self.assertEqual(names(brackets), [["f03", "f04", "f05"], ["f06", "f07", "f08"]])
        self.assertIn("incomplete bracket skipped (2 of 3): f00.jpg, f02.jpg", warnings)

    def test_five_shot_bracket_survives_one_damaged_frame(self):
        self.photos(0, 10)
        (self.dir / "f02.jpg").write_bytes(b"x")
        brackets, _warnings = group_brackets(find_frames(self.dir), frames_per_bracket=5)
        self.assertEqual([len(b) for b in brackets], [4, 5])


class GateRuleTests(TempFolder):
    def reasons(self, *images):
        paths = []
        for n, image in enumerate(images):
            paths.append(self.dir / f"{n}.tif")
            imwrite_any(paths[-1], image)
        return [r for r in gate.check_bracket(paths)["reasons"] if not r.startswith("incomplete")]

    def test_dark_and_bright_frames_of_a_bracket_are_normal(self):
        black, white = photo(0.5), photo(1.5)
        black[:80] = 0
        white[:80] = 255
        self.assertEqual(self.reasons(black, photo(), white), [])

    def test_dark_clipping_in_the_brightest_frame_still_counts(self):
        dark = [photo(level) for level in (0.2, 0.3, 0.4)]
        for image in dark:
            image[:80] = 0
        found = self.reasons(*dark)
        self.assertEqual(len(found), 2)                            # clipped, and a solid black block
        self.assertTrue(all(r.startswith("2.tif") for r in found))

    def test_grey_block_counts_in_any_frame(self):
        bright = photo(1.5)
        bright[:80] = 128
        self.assertIn("missing region", self.reasons(photo(0.5), photo(), bright)[0])

    def test_single_photo_check_is_unchanged(self):
        image = photo()
        image[:80] = 255
        imwrite_any(self.dir / "a.tif", image)
        self.assertEqual(gate.check_image(self.dir / "a.tif")["verdict"], "reject")

    def test_every_reason_has_plain_words(self):
        for reason in ("incomplete bracket: 2 frame(s), need 3", "incomplete bracket: EV spread 0.3 stops, need 1.5",
                       "incomplete bracket: exposure data missing, EV spread could not be measured",
                       "a.jpg: blur: sharpest tile scores 12.0 (reject below 20)",
                       "a.jpg: exposure: 40% of pixels are clipped dark",
                       "a.jpg: exposure: 40% of pixels are clipped bright",
                       "a.jpg: missing region: 9% of the frame is one solid block of colour (1, 1, 1)",
                       "a.jpg: corrupt: file could not be decoded (x)"):
            with self.subTest(reason=reason):
                text = gate.plain_reasons({"reasons": [reason]})[0]
                self.assertNotEqual(text, reason)
                for jargon in ("EV ", "clipped", "tile", "decoded"):
                    self.assertNotIn(jargon, text)

    def test_bracket_with_fewer_frames_than_the_others_gets_a_warning(self):
        fine = {"verdict": "ok", "reasons": [], "metrics": {}}
        flagged = gate.flag_missing_exposure(fine, 4, [5, 4, 5, 5])
        self.assertEqual(flagged["verdict"], "warn")
        self.assertIn("one exposure may be missing", flagged["reasons"][0])
        self.assertEqual(gate.flag_missing_exposure(fine, 5, [5, 4, 5, 5])["verdict"], "ok")
        self.assertEqual(gate.flag_missing_exposure(fine, 3, [3, 3, 3])["verdict"], "ok")
        self.assertEqual(gate.flag_missing_exposure({**fine, "verdict": "reject"}, 4, [5, 4, 5])["verdict"], "reject")


class WindowTests(TempFolder):
    VERDICTS = {"f00.jpg": ("ok", []),
                "f03.jpg": ("reject", ["f03.jpg: blur: sharpest tile scores 5.0 (reject below 20)"]),
                "f06.jpg": ("warn", ["incomplete bracket: EV spread 0.3 stops, need 1.5"])}

    def setUp(self):
        super().setUp()
        self.window = MainWindow()
        self.addCleanup(self.window.close)

    def scan(self):
        def check(paths):
            verdict, reasons = self.VERDICTS[Path(paths[0]).name]
            return {"verdict": verdict, "reasons": reasons, "metrics": {}}
        w = self.window
        with mock.patch("ui.main_window.check_bracket", side_effect=check):
            w.set_input(self.dir)
            self.assertFalse(w.process_button.isEnabled())
            deadline = time.monotonic() + 30
            while (w._busy or w._thread is not None or w._checks_left) and time.monotonic() < deadline:
                app.processEvents()
        self.assertFalse(w._busy or w._checks_left)
        return w

    def test_rows_summary_and_process_skip_rejected_brackets(self):
        self.photos(0, 9)
        w = self.scan()
        self.assertEqual(w.quality_summary.text(), "3 brackets: 1 OK, 1 warning, 1 rejected")
        self.assertEqual([i.data(QUALITY_ROLE)[0] for i in w.bracket_items], ["ok", "reject", "warn"])
        self.assertIn("— skipped: f03.jpg is too blurred to use", w.bracket_items[1].text())
        self.assertTrue(w.process_button.isEnabled())
        with mock.patch.object(w, "start_worker") as start:
            w.process_or_cancel()
        self.assertEqual(start.call_args.args[0].indices, [0, 2])           # the warning still runs
        self.assertEqual(w.progress.maximum(), 2)
        self.assertIn("too blurred", w.bracket_items[1].text())             # the reason stays on the row

    def test_process_stays_off_when_every_bracket_is_rejected(self):
        self.photos(3, 3)
        self.assertFalse(self.scan().process_button.isEnabled())

    def test_damaged_file_gets_its_own_red_row(self):
        self.photos(0, 3)
        (self.dir / "z.jpg").write_bytes(b"x")
        w = self.scan()
        rows = [w.list.item(i) for i in range(w.list.count())]
        row = next(r for r in rows if "z.jpg" in r.text())
        parsed = w.list.itemDelegate()._parse(w.list.indexFromItem(row))
        self.assertEqual((row.text(), parsed["kind"]), ("Damaged photo left out: z.jpg can't be read", "error"))
        self.assertIsNone(row.data(Qt.UserRole))

    def test_result_from_an_earlier_scan_is_ignored(self):
        self.photos(0, 3)
        w = self.scan()
        w.on_bracket_checked(w._quality_generation - 1, 0, {"verdict": "reject", "reasons": ["x"], "metrics": {}})
        self.assertFalse(w.rejected(0))


if __name__ == "__main__":
    unittest.main()
