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
from ui.main_window import MainWindow, frame_labels, load_frames
from ui.widgets import QUALITY_ROLE

app = QApplication.instance() or QApplication([])


def photo(level=1.0):
    noise = np.random.default_rng(0).integers(60, 160, (160, 240, 3)).astype(np.float32)
    return np.clip(noise * level, 0, 255).astype(np.uint8)


def scene(size=240, level=1.0):
    """Checkerboard: sharp edges both ways."""
    rows, cols = np.mgrid[:size * 2 // 3, :size] * 20 // size
    return cv2.merge([np.where((rows + cols) % 2, 170 * level, 80 * level).astype(np.uint8)] * 3)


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
        black, white = scene(level=0.5), scene(level=1.5)
        black[:80] = 0
        white[:80] = 255
        self.assertEqual(self.reasons(black, scene(), white), [])

    def test_dark_clipping_in_the_brightest_frame_still_counts(self):
        dark = [scene(level=level) for level in (0.2, 0.3, 0.4)]
        for image in dark:
            image[:80] = 0
        found = self.reasons(*dark)
        self.assertEqual(len(found), 2)                            # clipped, and a solid black block
        self.assertTrue(all(r.startswith("2.tif") for r in found))

    def test_grey_block_counts_in_any_frame(self):
        bright = scene(level=1.5)
        bright[:80] = 128
        self.assertIn("missing region", self.reasons(scene(level=0.5), scene(), bright)[0])

    def test_single_photo_check_is_unchanged(self):
        image = scene()
        image[:80] = 255
        imwrite_any(self.dir / "a.tif", image)
        self.assertEqual(gate.check_image(self.dir / "a.tif")["verdict"], "reject")

    def test_every_reason_has_plain_words(self):
        for reason in ("incomplete bracket: 2 photos, need 3", "incomplete bracket: EV spread 0.3 stops, need 1.5",
                       "incomplete bracket: exposure data missing, EV spread could not be measured",
                       "a.jpg: blur: edges are 2.51 px wide (reject above 2)",
                       "a.jpg: blur: edges are 1.44 px wide (warn above 1.1)",
                       "a.jpg: blur: too little clear detail to judge the sharpness",
                       "a.jpg: exposure: 40% of pixels are clipped dark",
                       "a.jpg: exposure: 40% of pixels are clipped bright",
                       "a.jpg: missing region: 9% of the frame is one solid block of colour (1, 1, 1)",
                       "a.jpg: lens: something may be covering it at the left",
                       "a.jpg: corrupt: file could not be decoded (x)"):
            with self.subTest(reason=reason):
                text = gate.plain_reasons({"reasons": [reason]})[0]
                self.assertNotEqual(text, reason)
                for jargon in ("EV ", "clipped", "px", "decoded"):
                    self.assertNotIn(jargon, text)

    def test_bracket_with_fewer_frames_than_the_others_gets_a_warning(self):
        fine = {"verdict": "ok", "reasons": [], "metrics": {}}
        flagged = gate.flag_missing_exposure(fine, 4, [5, 4, 5, 5])
        self.assertEqual(flagged["verdict"], "warn")
        self.assertIn("one exposure may be missing", flagged["reasons"][0])
        self.assertEqual(gate.flag_missing_exposure(fine, 5, [5, 4, 5, 5])["verdict"], "ok")
        self.assertEqual(gate.flag_missing_exposure(fine, 3, [3, 3, 3])["verdict"], "ok")
        self.assertEqual(gate.flag_missing_exposure({**fine, "verdict": "reject"}, 4, [5, 4, 5])["verdict"], "reject")


class BlurTests(TempFolder):
    """Edge width, on a picture as large as a phone photo: the blur sizes are full-size pixels."""

    @classmethod
    def setUpClass(cls):
        cls.sharp = scene(4096)
        cls.medium = cv2.GaussianBlur(cls.sharp, (0, 0), 5)
        cls.heavy = cv2.GaussianBlur(cls.sharp, (0, 0), 10)

    def check(self, image):
        imwrite_any(self.dir / "a.tif", image)
        return gate.check_image(self.dir / "a.tif")

    def bracket(self, *images):
        paths = [self.dir / f"{n}.tif" for n in range(len(images))]
        for path, image in zip(paths, images):
            imwrite_any(path, image)
        return [r for r in gate.check_bracket(paths)["reasons"] if "blur" in r]

    def test_sharp_edges_pass(self):
        self.assertEqual(self.check(self.sharp)["reasons"], [])

    def test_sigma_5_blur_warns(self):
        result = self.check(self.medium)
        self.assertEqual(result["verdict"], "warn")
        self.assertIn("warn above 1.1", result["reasons"][0])

    def test_sigma_10_blur_is_rejected(self):
        result = self.check(self.heavy)
        self.assertEqual(result["verdict"], "reject")
        self.assertIn("reject above 2", result["reasons"][0])

    def test_contrast_does_not_change_the_verdict(self):
        for image, verdict in ((self.sharp, "ok"), (self.medium, "warn"), (self.heavy, "reject")):
            faint = (image // 5 + 100).astype(np.uint8)
            with self.subTest(verdict=verdict):
                self.assertEqual(self.check(faint)["verdict"], verdict)

    def test_motion_in_one_direction_warns(self):
        streak = np.full((1, 15), 1 / 15, np.float32)
        for kernel in (streak, streak.T):
            self.assertEqual(self.check(cv2.filter2D(self.sharp, -1, kernel))["verdict"], "warn")

    def test_photo_without_detail_warns_instead_of_passing(self):
        ramp = np.tile(np.linspace(60, 180, 1024).astype(np.uint8), (680, 1))
        result = self.check(cv2.merge([ramp] * 3))
        self.assertEqual(result["verdict"], "warn")
        self.assertIsNone(result["metrics"]["edge_width"])

    def test_only_the_middle_exposure_of_a_bracket_is_judged(self):
        dark, bright = self.heavy // 2, np.clip(self.heavy * 1.4, 0, 255).astype(np.uint8)
        self.assertEqual(self.bracket(bright, self.sharp, dark), [])        # order on disk must not matter
        found = self.bracket(self.sharp // 2, np.clip(self.sharp * 1.4, 0, 255).astype(np.uint8), self.heavy)
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0].startswith("2.tif"))


class LensTests(TempFolder):
    """A finger or hand over the lens: dark, smooth, soft outline, at the edge of a sharp photo."""

    DARK, SKIN = (14, 15, 17), (38, 48, 72)          # BGR

    @staticmethod
    def room():
        """A light, sharp room, 1024 x 768."""
        rows, cols = np.mgrid[:768, :1024] // 48
        return cv2.merge([np.where((rows + cols) % 2, 190, 140).astype(np.uint8)] * 3)

    @classmethod
    def covered(cls, edge="bottom", depth=0.18, colour=DARK, blur=7.0):
        """The room with a rounded shape reaching `depth` into it from one edge. Blur 0: a crisp outline."""
        turns = ("bottom", "left", "top", "right").index(edge)
        room = np.rot90(cls.room(), turns).astype(np.float32)
        h, w = room.shape[:2]
        cover = np.zeros((h + 300, w), np.float32)           # drawn past the edge, so blurring does not lift it
        cv2.ellipse(cover, (w // 2, h + 100), (w // 3, round(depth * h) + 100), 0, 0, 360, 1.0, -1)
        if blur:
            cover = cv2.GaussianBlur(cover, (0, 0), blur)
        cover = cover[:h, :, None]
        mixed = room * (1 - cover) + np.float32(colour) * cover
        return np.rot90(np.rint(mixed).astype(np.uint8), -turns).copy()

    def edge(self, image):
        return gate.covered_edge(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))

    def bracket(self, *images):
        paths = [self.dir / f"{n}.tif" for n in range(len(images))]
        for path, image in zip(paths, images):
            imwrite_any(path, image)
        return gate.check_bracket(paths)

    def test_cover_is_found_and_the_right_edge_named(self):
        for edge in ("top", "bottom", "left", "right"):
            for depth in (0.1, 0.18, 0.3):
                for colour in (self.DARK, self.SKIN):
                    with self.subTest(edge=edge, depth=depth, colour=colour):
                        self.assertEqual(self.edge(self.covered(edge, depth, colour)), edge)

    def test_crisp_dark_furniture_is_not_a_cover(self):
        for depth in (0.1, 0.18, 0.3):
            with self.subTest(depth=depth):
                self.assertIsNone(self.edge(self.covered(depth=depth, blur=0)))

    def test_ordinary_dark_areas_are_not_covers(self):
        room = self.room()
        curtain = room.copy()
        curtain[:, :220] = np.where(np.arange(220) // 11 % 2, 34, 18)[None, :, None]
        ceiling = (room * np.clip(np.linspace(0.08, 1.6, 768), 0, 1)[:, None, None]).astype(np.uint8)
        shade = np.zeros((768, 1024), np.float32)
        cv2.ellipse(shade, (512, 768), (340, 140), 0, 0, 360, 1.0, -1)
        shadow = room.copy()
        shadow[384:] = 190                                   # a plain floor with a soft shadow: only a little darker
        shadow = (shadow * (1 - 0.35 * cv2.GaussianBlur(shade, (0, 0), 7))[..., None]).astype(np.uint8)
        blob = np.full((768, 1024), 200, np.uint8)
        cv2.circle(blob, (512, 384), 120, 15, -1)            # soft and dark, but not at an edge
        pictures = {"plain room": room, "curtain": curtain, "dark ceiling": ceiling, "shadow": shadow,
                    "night": (room * 0.06).astype(np.uint8), "plain wall": np.full_like(room, 170),
                    "black": np.zeros_like(room), "middle": cv2.merge([cv2.GaussianBlur(blob, (0, 0), 7)] * 3)}
        for name, image in pictures.items():
            with self.subTest(name):
                self.assertIsNone(self.edge(image))

    def test_it_warns_in_plain_words_and_never_rejects(self):
        for edge, where in (("bottom", "at the bottom"), ("top", "at the top"),
                            ("left", "on the left"), ("right", "on the right")):
            imwrite_any(self.dir / "a.tif", self.covered(edge))
            result = gate.check_image(self.dir / "a.tif")
            with self.subTest(edge=edge):
                self.assertEqual((result["verdict"], result["metrics"]["covered_edge"]), ("warn", edge))
                self.assertEqual(gate.plain_reasons({"reasons": [f"a.tif: {r}" for r in result["reasons"]]}),
                                 [f"Something may be covering the lens {where}. "
                                  "Check that edge, or crop it on the Straighten page."])

    def test_only_the_middle_exposure_counts(self):
        room, hand = self.room(), self.covered()
        dark, bright = (lambda im: im // 2), (lambda im: np.clip(im * 1.3, 0, 255).astype(np.uint8))
        self.assertFalse([r for r in self.bracket(dark(hand), room, bright(hand))["reasons"] if "lens" in r])
        result = self.bracket(bright(room), hand, dark(room))
        self.assertEqual([r for r in result["reasons"] if "lens" in r],
                         ["1.tif: lens: something may be covering it at the bottom"])
        self.assertEqual(result["verdict"], "warn")

    def test_photo_blurred_all_over_gets_the_blur_reason_only(self):
        imwrite_any(self.dir / "a.tif", cv2.GaussianBlur(self.covered(), (0, 0), 3))
        reasons = gate.check_image(self.dir / "a.tif")["reasons"]
        self.assertEqual([r.split(":")[0] for r in reasons], ["blur"])

    def test_rejected_bracket_gives_the_real_reason_first(self):
        lost = np.clip(self.room() * 1.3, 0, 255).astype(np.uint8)
        lost[:200] = 128
        result = self.bracket(self.room() // 2, self.covered(), lost)
        self.assertEqual(result["verdict"], "reject")
        reasons = [r for r in result["reasons"] if not r.startswith("incomplete")]
        self.assertTrue(reasons[0].startswith("2.tif: missing region"))
        self.assertIn("lens", reasons[-1])


class WindowTests(TempFolder):
    VERDICTS = {"f00.jpg": ("ok", []),
                "f03.jpg": ("reject", ["f03.jpg: blur: edges are 2.51 px wide (reject above 2)"]),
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

    def test_single_photo_has_no_missing_exposure_warning(self):
        self.photos(0, 1)
        (self.dir / "ignored.heic").write_bytes(b"unsupported")
        (single,), _ = group_brackets(find_frames(self.dir))
        result = gate.check_bracket([single[0]["path"]])
        self.assertFalse(any("incomplete" in r for r in result["reasons"]))
        self.assertEqual(result, gate.flag_missing_exposure(result, 1, [1, 3, 3]))
        self.assertTrue(self.scan().bracket_items[0].text().startswith("Single photo"))

    def test_lone_raw_is_developed_without_merge_or_alignment(self):
        from processing.single_image import prepare_single

        path = self.dir / "one.dng"
        reports = []
        image = photo()
        with mock.patch("processing.single_image.rawpy.imread") as reader:
            raw = reader.return_value.__enter__.return_value
            raw.postprocess.return_value = image
            out, _ = prepare_single(path, True, False, lambda *args: reports.append(args))
        raw.postprocess.assert_called_once_with(use_camera_wb=True, output_bps=8, half_size=True)
        self.assertTrue(np.array_equal(out, image))
        for step in ("merge", "align"):
            self.assertIn((step, "skipped", "Single photo"), reports)

    def test_frame_order_exposure_and_thumbnail_limit(self):
        frames = []
        for i, shutter in enumerate((1/20, 1/320, 1/80)):
            path = self.dir / f"{i}.tif"
            imwrite_any(path, scene(800))
            frames.append(dict(path=path, exposure=shutter, f_number=4, iso=100))
        labelled = frame_labels(frames, load_frames(frames), None)
        self.assertEqual([label for _, label in labelled], ["Dark · 1/320", "Middle · 1/80", "Bright · 1/20"])
        self.assertTrue(all(max(im.width(), im.height()) == 400 for im, _ in labelled))

    def test_click_rejected_bracket_shows_all_frames_and_reason(self):
        self.photos(3, 3)
        w = self.scan()
        w.list.setCurrentItem(w.bracket_items[0])
        self.assertTrue(w._frame_pool.waitForDone(5000))
        app.processEvents()
        self.assertEqual(len(w.before_pane.frames + w.after_pane.frames), 3)
        self.assertNotIn("too blurred", w.panel.note.text())    # the Exposures page: it is not about blur
        w.pick_step("check")
        self.assertIn("too blurred", w.panel.note.text())
        self.assertFalse(w.panel.note.isHidden())
        for i in range(1, 22):
            w.on_frames_ready(w._thumb_generation, i, [])
        self.assertEqual(list(w._frame_cache), list(range(2, 22)))

    def test_rows_summary_and_process_skip_rejected_brackets(self):
        self.photos(0, 9)
        w = self.scan()
        self.assertEqual(w.quality_summary.text(), "3 photos: 1 OK, 1 warning, 1 rejected")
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
