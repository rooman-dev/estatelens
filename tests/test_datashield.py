"""DataShield (processing/datashield.py): web export, metadata, and GPS removal.

The GPS tests need ExifTool (to put GPS into a test photo and read it back).
Without it they are reported as skipped, not passed: GPS removal is then unverified.
"""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from processing import datashield as D

EXIFTOOL = shutil.which("exiftool")


def photo(height=300, width=400):
    y, x = np.mgrid[:height, :width]
    return np.dstack([x * 255 // width, y * 255 // height, np.full((height, width), 128)]).astype(np.uint8)


def exif(path, *args):
    run = subprocess.run([EXIFTOOL, "-s", "-s", "-s", *args, str(path)], capture_output=True, text=True)
    return run.stdout.strip()


class WebExportTests(unittest.TestCase):
    def test_web_path_sits_in_web_folder(self):
        self.assertEqual(D.web_path(Path("out/house_fused.jpg")), Path("out/web/house_fused_web.jpg"))

    def test_large_image_shrinks_to_2048_long_edge(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src.jpg"
            cv2.imwrite(str(src), photo())
            result = D.web_step(photo(2000, 3000), src, Path(d) / "house_fused.jpg")
            self.assertEqual((result.width, result.height), (2048, 1365))
            self.assertEqual(cv2.imread(str(D.web_path(Path(d) / "house_fused.jpg"))).shape[:2], (1365, 2048))
            self.assertEqual(result.quality, D.DEFAULT_QUALITY)

    def test_size_and_quality_can_be_chosen(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / "src.jpg", Path(d) / "house_fused.jpg"
            cv2.imwrite(str(src), photo())
            image = np.random.default_rng(1).integers(0, 255, (2000, 3000, 3), np.uint8)
            sizes = []
            for edge, quality, expected in ((1600, 85, (1600, 1067)), (None, 85, (3000, 2000)), (1600, 60, (1600, 1067))):
                result = D.web_step(image, src, out, max_long_edge=edge, quality=quality)
                self.assertEqual((result.width, result.height, result.quality), (*expected, quality))
                sizes.append(result.bytes)
            self.assertLess(sizes[2], sizes[0])

    def test_small_image_is_never_enlarged(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src.jpg"
            cv2.imwrite(str(src), photo())
            result = D.web_step(photo(300, 400), src, Path(d) / "house_fused.jpg")
            self.assertEqual((result.width, result.height), (400, 300))

    def test_remove_web_deletes_only_the_web_copy(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "house_fused.jpg"
            cv2.imwrite(str(out), photo())
            D.web_step(photo(), out, out)
            D.remove_web(out)
            self.assertFalse(D.web_path(out).exists())
            self.assertTrue(out.exists())

    def test_without_exiftool_it_still_exports_and_says_no_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src.jpg"
            cv2.imwrite(str(src), photo())
            with patch("processing.datashield.shutil.which", return_value=None):
                result = D.web_step(photo(), src, Path(d) / "house_fused.jpg")
            self.assertFalse(result.exif_copied)
            self.assertTrue(result.path.exists())
            self.assertIn("no metadata", D.web_note(result))


@unittest.skipUnless(EXIFTOOL, "ExifTool not installed: GPS removal NOT verified")
class NoConsoleWindowTests(unittest.TestCase):
    def test_every_helper_program_starts_without_a_window(self):
        import ast
        from processing import datashield
        calls = [node for node in ast.walk(ast.parse(Path(datashield.__file__).read_text(encoding="utf-8")))
                 if isinstance(node, ast.Call) and ast.unparse(node.func) in ("subprocess.run", "subprocess.Popen")]
        self.assertEqual(len(calls), 4)                 # cjpeg, and ExifTool three times
        for call in calls:
            flags = [ast.unparse(k.value) for k in call.keywords if k.arg == "creationflags"]
            self.assertEqual(flags, ["NO_WINDOW"], ast.unparse(call))
        self.assertEqual(datashield.NO_WINDOW, getattr(subprocess, "CREATE_NO_WINDOW", 0))


class GpsRemovalTests(unittest.TestCase):
    """Made-up coordinates are written into a source photo; the web copy must not carry them."""

    def _source_with_gps(self, folder):
        src = Path(folder) / "phone.jpg"
        cv2.imwrite(str(src), photo())
        subprocess.run([EXIFTOOL, "-q", "-overwrite_original", "-Make=TestCam", "-Model=Unit",
                        "-GPSLatitude=51.5", "-GPSLatitudeRef=N", "-GPSLongitude=0.12", "-GPSLongitudeRef=W",
                        "-XMP-exif:GPSLatitude=51.5 N", "-XMP-exif:GPSLongitude=0.12 W", str(src)], check=True)
        self.assertNotEqual(exif(src, "-gps:all"), "")       # the test photo really has GPS
        return src

    def test_gps_removed_and_camera_details_kept(self):
        with tempfile.TemporaryDirectory() as d:
            src = self._source_with_gps(d)
            result = D.web_step(photo(), src, Path(d) / "house_fused.jpg")
            self.assertTrue(result.exif_copied)
            self.assertEqual(exif(result.path, "-gps:all"), "")
            self.assertEqual(exif(result.path, "-xmp:all"), "")  # XMP GPS gone too
            self.assertEqual(exif(result.path, "-Make"), "TestCam")
            self.assertEqual(exif(result.path, "-Model"), "Unit")

    def test_control_keep_gps_keeps_it(self):
        """Proves the stripping step, not something else, is what removes GPS."""
        with tempfile.TemporaryDirectory() as d:
            src = self._source_with_gps(d)
            result = D.export_image(photo(), src, Path(d) / "kept.jpg", keep_gps=True)
            self.assertNotEqual(exif(result.path, "-gps:all"), "")


if __name__ == "__main__":
    unittest.main()
