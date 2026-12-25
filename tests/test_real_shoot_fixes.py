"""Fixes for problems seen on hand-held phone brackets (1 Dec 2026), tested on generated inputs."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from core import memory_guard, prototype as P, truevertical
from processing import datashield as D, lumamerge, tonesync as T
from ui.messages import plain_warning


def frame(exposure, lens="main", name="a.dng"):
    return {"path": Path(name), "timestamp": None, "exposure": exposure, "f_number": 2.0, "iso": 100,
            "bias": None, "lens": lens}


class ShotProblemsTests(unittest.TestCase):
    def test_normal_bracket_has_no_warning(self):
        self.assertEqual(P.bracket_warnings([frame(t) for t in (1 / 400, 1 / 100, 1 / 25)]), [])
        self.assertEqual(P.bracket_warnings([frame(1 / 100 * 2 ** (ev * 2 / 3)) for ev in (-1, 0, 1)]), [])

    def test_repeated_exposure_is_reported(self):
        self.assertIn("repeated exposure", P.bracket_warnings([frame(t) for t in (1 / 400, 1 / 25, 1 / 25)])[0])

    def test_frame_from_another_lens_is_left_out(self):
        frames = [frame(1 / 400, "wide"), frame(1 / 100), frame(1 / 25)]
        kept, others = P.one_lens(frames)
        self.assertEqual((kept, others), (frames[1:], frames[:1]))
        self.assertEqual(P.bracket_warnings(frames)[0], "⚠ 1 exposure left out: taken with another lens")
        self.assertEqual(plain_warning("⚠ 2 frame(s) from another lens left out · "),     # saved by an earlier version
                         "⚠ 2 exposures left out: taken with another lens · ")

    def test_lens_is_not_guessed_when_exif_lacks_it_or_there_is_no_majority(self):
        for lenses in ((None, "main", "main"), ("a", "b", "c"), ("a", "a", "a")):
            frames = [frame(1 / t, lens) for t, lens in zip((400, 100, 25), lenses)]
            self.assertEqual(P.one_lens(frames), (frames, []))

    def test_phone_raw_and_jpeg_names_pair_up(self):
        stem = lambda n: P.pair_stem(Path(n))
        self.assertEqual(stem("PXL_20260101_101010101.RAW-01.jpg"), stem("PXL_20260101_101010101.RAW-02.ORIGINAL.dng"))
        self.assertEqual(stem("PXL_1.RAW-01.COVER.jpg"), stem("PXL_1.RAW-02.ORIGINAL.dng"))
        self.assertEqual(stem("IMG_0001.JPG"), stem("IMG_0001.CR2"))
        self.assertNotEqual(stem("IMG_0001.JPG"), stem("IMG_0002.CR2"))

    def test_memory_guard_uses_the_largest_frame(self):
        with patch.object(memory_guard, "frame_megapixels", side_effect=lambda p, half: {"s": 1, "b": 9}[p.stem]):
            need = memory_guard.estimate_mb([{"path": Path("s.dng")}, {"path": Path("b.dng")}], False)
        self.assertEqual(need, memory_guard.MB_PER_FRAME_MEGAPIXEL * 9 * 2)


class ExposureGapTests(unittest.TestCase):
    def test_only_a_repeat_next_to_a_big_gap_gets_a_middle_exposure(self):
        from core.prototype import exposure_gap
        gap = [frame(e, name=n) for e, n in ((1 / 5000, "dark.dng"), (1 / 45, "a.dng"), (1 / 45, "b.dng"))]
        dark, bright, ratio = exposure_gap(gap)
        self.assertEqual((dark["path"].name, bright["path"].name), ("dark.dng", "b.dng"))
        self.assertAlmostEqual(ratio, 5000 / 45, places=3)
        self.assertIsNone(exposure_gap([frame(e) for e in (1 / 800, 1 / 45, 1 / 45)]))      # small gap
        self.assertIsNone(exposure_gap([frame(e) for e in (1 / 5000, 1 / 400, 1 / 45)]))    # a normal bracket
        self.assertIsNone(exposure_gap([frame(e, name="a.jpg") for e in (1 / 5000, 1 / 45, 1 / 45)]))
        self.assertIsNone(exposure_gap(gap[:2]))

    def test_middle_exposure_is_what_the_camera_would_have_taken(self):
        def develop(light):                     # rawpy's default tone curve
            light = np.clip(light, 0, 1)
            return (255 * np.where(light < 0.018, 4.5 * light, 1.099 * light ** 0.45 - 0.099)).astype(np.float32)
        light = np.linspace(0, 1, 500)
        made = lumamerge.middle_exposure(develop(light / 100), 100)
        np.testing.assert_allclose(made, develop(light / 10), atol=0.5)

    def test_wall_that_clips_colour_by_colour_is_not_taken_for_movement(self):
        """A warm lit wall turns white in red first and blue last; something dark that moved is still found."""
        def develop(light):
            light = np.clip(light, 0, 1)
            return (255 * np.where(light < 0.018, 4.5 * light, 1.099 * light ** 0.45 - 0.099)).astype(np.float32)
        rng = np.random.default_rng(0)
        glow = np.tile(np.geomspace(0.05, 6, 900, dtype=np.float32), (600, 1))
        scene = np.dstack([glow, 0.8 * glow, 0.45 * glow])
        dark = np.round(develop(scene / 100) + rng.normal(0, 0.5, scene.shape)).clip(0, 255).astype(np.float32)
        moved = scene.copy()
        moved[380:560, 620:800] = 0.05
        middle = lumamerge.middle_exposure(dark, 100)
        still = lumamerge.remove_ghosts([dark, middle, develop(scene)], made=True)
        self.assertLess(still.fractions[2], 0.002)
        result = lumamerge.remove_ghosts([dark, middle, develop(moved)], made=True)
        self.assertGreater(result.images[2][420:520, 660:760].mean(), 200)       # the dark thing is gone
        np.testing.assert_array_equal(result.images[2][:250], develop(moved)[:250])


class ToneGroupTests(unittest.TestCase):
    def test_unsure_photos_are_neither_interiors_nor_exteriors(self):
        self.assertEqual(T.scene_group(True, 0.9), "exterior")
        self.assertEqual(T.scene_group(False, 0.8), "interior")
        self.assertEqual(T.scene_group(False, 0.2), T.UNSURE_GROUP)

    def test_unsure_photos_are_left_alone_even_when_there_are_enough(self):
        with tempfile.TemporaryDirectory() as d:
            items = []
            for k, level in enumerate((60, 120, 180)):
                out = Path(d) / f"{k}.jpg"
                cv2.imwrite(str(out), np.full((60, 80, 3), level, np.uint8))
                items.append({"name": str(k), "out_path": out, "source_path": out, "group": T.UNSURE_GROUP})
            before = [i["out_path"].read_bytes() for i in items]
            outcome = T.tone_step(items)
            self.assertEqual({s for s, _, _ in outcome.values()}, {"skipped"})
            self.assertEqual([i["out_path"].read_bytes() for i in items], before)
            self.assertEqual(T.short_note(*outcome["0"]), "tone kept (scene unsure)")

    def test_running_batch_tone_sync_twice_gives_the_same_images(self):
        import json
        from core import scheduler
        from tests.test_tonesync import room
        with tempfile.TemporaryDirectory() as d:
            conn = scheduler.connect(Path(d) / "jobs.db")
            outs = []
            for k, level in enumerate((0.55, 0.7, 0.85)):
                outs.append(Path(d) / f"r{k}.jpg")
                cv2.imwrite(str(outs[-1]), room(level, seed=k))
                with conn:
                    conn.execute("INSERT INTO jobs (bracket_files, status, output_path, created_at, settings) "
                                 "VALUES (?, 'complete', ?, 'now', '{}')", (json.dumps([str(outs[-1])]), str(outs[-1])))
            original = [o.read_bytes() for o in outs]
            with patch("processing.scenesense.is_exterior", return_value=(False, 0.9)):
                scheduler.tone_sync_completed(conn, web_export=False)
                first = [o.read_bytes() for o in outs]
                scheduler.tone_sync_completed(conn, web_export=False)
            conn.close()
            self.assertNotEqual(first, original)                       # it did change something
            self.assertEqual([o.read_bytes() for o in outs], first)    # but only once


class TrueVerticalTests(unittest.TestCase):
    def test_lines_already_vertical_are_not_warped(self):
        from tests.test_truevertical_regression import pillars
        with patch.object(truevertical, "_rotation_to_vertical", return_value=(np.eye(3), 0.5)):
            image = pillars(1200, 900)
            out, diag = truevertical.correct_perspective_with_diagnostics(image)
        self.assertFalse(diag["applied"])
        self.assertTrue(np.array_equal(out, image))


def segment(marker, body):
    return b"\xff" + bytes([marker]) + (len(body) + 2).to_bytes(2, "big") + body


def exif(tag):
    entry = tag.to_bytes(2, "big") + b"\x00\x04" + b"\x00\x00\x00\x01" + b"\x00\x00\x00\x1a"
    return b"Exif\0\0MM\x00\x2a\x00\x00\x00\x08\x00\x01" + entry + b"\x00\x00\x00\x00"


class LocationCheckTests(unittest.TestCase):
    """Needs no ExifTool: location_data() reads the JPEG itself."""

    LEAKS = {"EXIF GPS": segment(0xE1, exif(0x8825)),
             "XMP": segment(0xE1, b"http://ns.adobe.com/xap/1.0/\0<x/>"),
             "IPTC/Photoshop": segment(0xED, b"Photoshop 3.0\0city"),
             "comment": segment(0xFE, b"12 Some Street")}

    def _jpeg(self, extra=b"", tail=b""):
        data = cv2.imencode(".jpg", np.full((40, 60, 3), 90, np.uint8))[1].tobytes()
        return data[:2] + extra + data[2:] + tail

    def _check(self, data):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.jpg"
            path.write_bytes(data)
            return D.location_data(path)

    def test_every_place_location_can_hide_is_found(self):
        for name, seg in self.LEAKS.items():
            self.assertEqual(self._check(self._jpeg(seg)), [name])
        self.assertEqual(self._check(self._jpeg(tail=b"embedded video with gps")), ["data after the image"])

    def test_clean_files_and_plain_camera_exif_pass(self):
        self.assertEqual(self._check(self._jpeg()), [])
        self.assertEqual(self._check(self._jpeg(segment(0xE1, exif(0x010F)))), [])

    def test_unreadable_exif_counts_as_a_leak(self):
        self.assertEqual(self._check(self._jpeg(segment(0xE1, b"Exif\0\0??broken"))), ["EXIF GPS"])

    def test_export_drops_all_metadata_if_the_copy_leaked(self):
        """Simulates an ExifTool that let location through: the exported file must still be clean."""
        for name, seg in self.LEAKS.items():
            def leaky_copy(_source, jpeg, _w, _h, keep_gps=False):
                data = Path(jpeg).read_bytes()
                Path(jpeg).write_bytes(data[:2] + seg + data[2:])
                return True

            with self.subTest(leak=name), tempfile.TemporaryDirectory() as d, \
                    patch.object(D, "copy_metadata", side_effect=leaky_copy):
                result = D.export_image(np.full((40, 60, 3), 90, np.uint8), Path(d) / "s.dng", Path(d) / "o.jpg")
                self.assertEqual(D.location_data(result.path), [])
                self.assertFalse(result.exif_copied)


if __name__ == "__main__":
    unittest.main()
