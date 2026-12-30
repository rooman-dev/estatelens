"""One shot saved as IMG_1.dng and IMG_1.jpg, where only the JPEG says when it was taken."""

import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image
from PIL.TiffImagePlugin import IFDRational

from core import prototype
from core.prototype import bracket_warnings, brightness, exposure_order, find_frames, group_brackets, is_pair, load_image
from processing import quality_gate, window_sky

START = datetime(2026, 12, 28, 15, 40)


def shot(name, seconds, exposure):
    """What find_frames() gives for a RAW whose JPEG has the time."""
    jpeg = {"path": Path(f"{name}.jpg"), "timestamp": START + timedelta(seconds=seconds), "exposure": exposure,
            "f_number": 1.85, "iso": 47.0, "bias": None, "lens": None, "damage": None}
    return {**jpeg, "path": Path(f"{name}.dng"), "jpeg": jpeg}


def names(brackets):
    return [[f["path"].name for f in bracket] for bracket in brackets]


class GroupingTests(unittest.TestCase):
    def test_every_shot_is_its_own_photo_made_of_both_files(self):
        brackets, warnings = group_brackets([shot("a", 0, 1 / 145), shot("b", 5, 1 / 112), shot("c", 20, 1 / 227)])
        self.assertEqual(names(brackets), [["a.dng", "a.jpg"], ["b.dng", "b.jpg"], ["c.dng", "c.jpg"]])
        self.assertEqual(warnings, [])
        self.assertTrue(all(is_pair(b) and not bracket_warnings(b) for b in brackets))
        self.assertEqual(names([sorted(brackets[0][::-1], key=exposure_order)]), [["a.dng", "a.jpg"]])

    def test_two_shots_close_together_are_not_skipped(self):
        self.assertEqual(len(group_brackets([shot("a", 0, 1 / 100), shot("b", 3, 1 / 100)])[0]), 2)

    def test_a_real_hdr_set_is_still_one_photo_of_its_raws(self):
        frames = [shot("a", 0, 1 / 400), shot("b", 2, 1 / 100), shot("c", 4, 1 / 25), shot("d", 60, 1 / 100)]
        self.assertEqual(names(group_brackets(frames)[0]), [["a.dng", "b.dng", "c.dng"], ["d.dng", "d.jpg"]])

    def test_other_photos_in_the_folder_are_grouped_as_before(self):
        others = [{**shot(n, 100 + i, 1 / 100)["jpeg"], "path": Path(n + ".nef"), "exposure": 2 ** i / 100}
                  for i, n in enumerate("xyz")]
        self.assertEqual(names(group_brackets(others + [shot("a", 0, 1 / 100)])[0]),
                         [["a.dng", "a.jpg"], ["x.nef", "y.nef", "z.nef"]])


class FileTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        noise = np.random.default_rng(2).integers(0, 255, (30, 40, 3), np.uint8)
        self.picture = Image.fromarray(cv2.resize(noise, (400, 300)))

    def jpeg(self, name, orientation=1, dated=True):
        exif = Image.Exif()
        exif[274] = orientation
        if dated:
            exif.get_ifd(0x8769).update({36867: "2026:12:28 15:40:29", 33434: IFDRational(1, 145), 33437: IFDRational(37, 20), 34855: 47})
        self.picture.save(self.folder / name, exif=exif, quality=95)
        return self.folder / name

    def test_the_raw_takes_time_and_exposure_from_its_jpeg(self):
        self.jpeg("a.jpg")
        (self.folder / "a.dng").write_bytes(b"MM\0*" + b"\0" * 40)
        real = prototype.damage
        with mock.patch.object(prototype, "damage", lambda p: None if p.suffix == ".dng" else real(p)):
            (frame,) = find_frames(self.folder)
            ((raw, jpeg),), warnings = group_brackets([frame])
            self.jpeg("a.jpg", dated=False)
            (plain,) = find_frames(self.folder)
        self.assertEqual((raw["path"].name, jpeg["path"].name, warnings), ("a.dng", "a.jpg", []))
        self.assertEqual(raw["timestamp"], datetime(2026, 12, 28, 15, 40, 29))
        self.assertEqual(brightness(raw), brightness(jpeg))
        self.assertNotIn("jpeg", plain)         # nothing to take from it: as before

    def dng(self, name, seconds, exposure):
        """A file with the time and exposure in its "Image" tags only, as some Pixel 7 DNGs have."""
        time = (START + timedelta(seconds=seconds)).strftime("%Y:%m:%d %H:%M:%S")
        tags = {306: time, 33434: IFDRational(*exposure), 33437: IFDRational(37, 20), 34855: 47}
        self.picture.save(self.folder / name, format="TIFF", tiffinfo=tags)

    def find(self):
        """find_frames(), with the made-up DNGs taken as sound."""
        real = prototype.damage
        with mock.patch.object(prototype, "damage", lambda p: None if p.suffix == ".dng" else real(p)):
            return find_frames(self.folder)

    def test_dngs_with_only_image_tags_become_one_bracket(self):
        self.dng("a.dng", 0, (1, 100))          # 0, -4 and +4 EV
        self.dng("b.dng", 2, (1, 1600))
        self.dng("c.dng", 4, (16, 100))
        frames = self.find()
        self.assertEqual([f["timestamp"] for f in frames], [START + timedelta(seconds=s) for s in (0, 2, 4)])
        self.assertEqual([(f["f_number"], f["iso"]) for f in frames], [(1.85, 47)] * 3)
        brackets, warnings = group_brackets(frames)
        self.assertEqual((names(brackets), warnings), ([["a.dng", "b.dng", "c.dng"]], []))
        self.assertEqual(names([sorted(brackets[0], key=exposure_order)]), [["b.dng", "a.dng", "c.dng"]])

    def test_a_dng_with_image_tags_and_a_jpeg_still_takes_the_jpegs(self):
        self.dng("a.dng", 600, (1, 10))
        self.jpeg("a.jpg")
        (frame,) = self.find()
        self.assertEqual(frame["timestamp"], datetime(2026, 12, 28, 15, 40, 29))
        self.assertAlmostEqual(frame["exposure"], 1 / 145)
        ((raw, jpeg),), warnings = group_brackets([frame])
        self.assertEqual((raw["path"].name, jpeg["path"].name, warnings), ("a.dng", "a.jpg", []))
        self.jpeg("a.jpg", dated=False)
        (plain,) = self.find()
        self.assertIsNone(plain["timestamp"])   # its partner has no time either: as before

    def test_image_datetime_is_not_used_for_a_jpeg_or_tiff(self):
        exif = Image.Exif()
        exif[306] = "2026:12:28 15:40:29"
        self.picture.save(self.folder / "a.jpg", exif=exif)
        self.picture.save(self.folder / "b.dng", format="JPEG", exif=exif)     # a JPEG named like a RAW
        self.dng("c.tif", 0, (1, 100))
        frames = self.find()
        self.assertEqual([(f["path"].name, f["timestamp"]) for f in frames],
                         [("a.jpg", None), ("b.dng", None), ("c.tif", None)])

    def test_a_jpeg_with_two_endings_is_still_the_partner(self):
        self.jpeg("IMG_1.jpg.jpeg")
        (self.folder / "IMG_1.dng").write_bytes(b"MM\0*" + b"\0" * 40)
        real = prototype.damage
        with mock.patch.object(prototype, "damage", lambda p: None if p.suffix == ".dng" else real(p)):
            frames = find_frames(self.folder)
        brackets, warnings = group_brackets(frames)
        self.assertEqual((names(brackets), warnings), ([["IMG_1.dng", "IMG_1.jpg.jpeg"]], []))
        self.assertTrue(is_pair(brackets[0]))
        self.assertFalse(is_pair([Path("IMG_1.dng"), Path("IMG_2.jpg.jpeg")]))

    def test_a_pair_is_never_said_to_have_moved(self):
        jpg, dng, warnings = self.jpeg("a.jpg"), self.folder / "a.dng", []
        dng.write_bytes(b"MM\0*" + b"\0" * 40)
        frames = [{**f, "path": p} for f, p in zip(group_brackets([shot("a", 0, 1 / 100)])[0][0], (dng, jpg))]
        pictures = [np.full((300, 400, 3), 20, np.float32), load_image(jpg, False)]
        with mock.patch.object(prototype, "load_image", side_effect=pictures):
            out = prototype.prepare_frames(frames, False, False, warnings)
        self.assertEqual(warnings, [])
        self.assertIs(out[0], pictures[0])

    def test_the_check_looks_at_the_jpeg_and_misses_no_exposure(self):
        jpg = self.jpeg("a.jpg")
        dng = self.folder / "a.dng"
        dng.write_bytes(b"MM\0*" + b"\0" * 40)
        result = quality_gate.check_bracket([dng, jpg])
        self.assertEqual(result["verdict"], quality_gate.check_image(jpg)["verdict"])
        self.assertEqual(quality_gate.flag_missing_exposure(result, 2, [2, 3, 3]), result)

    def test_window_sky_uses_the_one_raw_of_a_pair(self):
        bracket = group_brackets([shot("a", 0, 1 / 100)])[0][0]
        with mock.patch.object(window_sky.rawpy, "imread") as read:
            read.return_value.__enter__.return_value.postprocess.return_value = np.full((2, 2, 3), 65535, np.uint16)
            self.assertEqual(window_sky.darkest_exposure(bracket).max(), 1)
            self.assertIsNone(window_sky.darkest_exposure(bracket[:1]))
        self.assertEqual(read.call_args.args, ("a.dng",))

    def test_a_jpeg_taken_upright_is_read_upright_everywhere(self):
        from ui import main_window as window
        path = self.jpeg("a.jpg", orientation=6)
        self.assertEqual(load_image(path, False).shape, (400, 300, 3))
        self.assertEqual(window.raw_size(path), (300, 400))
        self.assertEqual(window.load_before_image(path)[1], (300, 400))
        picture, size = window.fit_preview(path)
        self.assertEqual((size, picture.width(), picture.height()), ((300, 400), 300, 400))


if __name__ == "__main__":
    unittest.main()
