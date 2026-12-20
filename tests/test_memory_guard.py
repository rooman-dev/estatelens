"""Memory guard (core/memory_guard.py): never start a fusion that won't fit in free memory."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from core import memory_guard as G

REAL_RAW = Path(r"D:\downloads on D\mobisystems-drive-download-2026-11-28_10_22_58+0000\SAM_9292.SRW")


def tiff_bracket(folder, frames=3, height=96, width=128):
    y, x = np.mgrid[:height, :width]
    scene = np.dstack([40 + x % 200, 60 + y % 180, np.full((height, width), 90)]).astype(np.float32)
    bracket = []
    for k in range(frames):
        path = Path(folder) / f"f{k}.tif"
        cv2.imwrite(str(path), (np.clip(scene * (0.5 + k * 0.6), 0, 255) / 255 * 65535).astype(np.uint16))
        bracket.append({"path": path})
    return bracket


class EstimateTests(unittest.TestCase):
    def test_frame_size_full_and_half(self):
        with tempfile.TemporaryDirectory() as d:
            b = tiff_bracket(d, height=1000, width=2000)
            self.assertAlmostEqual(G.frame_megapixels(b[0]["path"], half_size=False), 2.0)
            self.assertAlmostEqual(G.frame_megapixels(b[0]["path"], half_size=True), 0.5)

    def test_estimate_is_linear_in_frames_and_pixels(self):
        with tempfile.TemporaryDirectory() as d:
            three = tiff_bracket(d, frames=3, height=1000, width=1000)
            self.assertAlmostEqual(G.estimate_mb(three, False), G.MB_PER_FRAME_MEGAPIXEL * 1.0 * 3)
            self.assertAlmostEqual(G.estimate_mb(three, True), G.estimate_mb(three, False) / 4)
            self.assertAlmostEqual(G.estimate_mb(three + three[:2], False), G.estimate_mb(three, False) * 5 / 3)

    @unittest.skipUnless(REAL_RAW.exists(), "real RAW test file not on this machine")
    def test_raw_header_size_equals_decoded_size(self):
        from core.prototype import load_image
        image = load_image(REAL_RAW, half_size=True)
        self.assertAlmostEqual(G.frame_megapixels(REAL_RAW, half_size=True),
                               image.shape[0] * image.shape[1] / 1e6, places=4)


class ChoiceTests(unittest.TestCase):
    def test_half_size_request_is_honoured_when_it_fits(self):
        with tempfile.TemporaryDirectory() as d:
            b = tiff_bracket(d, height=1000, width=1000)   # half size needs ~60 MB
            self.assertEqual(G.choose_tile_size(b, want_half=True, available_mb=400), 0)

    def test_bracket_that_does_not_fit_at_half_size_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            b = tiff_bracket(d, height=1000, width=1000)
            with self.assertRaisesRegex(G.NotEnoughMemory, "even at half size"):
                G.choose_tile_size(b, True, available_mb=350)

    def test_full_size_when_it_fits(self):
        with tempfile.TemporaryDirectory() as d:
            b = tiff_bracket(d, height=1000, width=1000)   # needs 62 MB x 3 x 1.3 = ~242 MB
            self.assertEqual(G.choose_tile_size(b, want_half=False, available_mb=2000), 0)

    def test_full_size_refused_if_only_half_would_fit(self):
        with tempfile.TemporaryDirectory() as d:
            b = tiff_bracket(d, height=1000, width=1000)
            with self.assertRaisesRegex(G.NotEnoughMemory, G.TILES_TOO_LARGE):
                G.choose_tile_size(b, False, available_mb=400)

    def test_largest_safe_tile_includes_frame_buffers_and_guide(self):
        with patch.object(G, "frame_megapixels", return_value=51.0):
            for frames in (3, 5):
                for edge in (512, 1024, 2048, 3072):
                    with self.subTest(frames=frames, edge=edge):
                        budget = G.estimate_tiled_mb(51, frames, edge) + 0.1
                        free = G.RESERVE_MB + budget * G.SAFETY_FACTOR
                        chosen = G.choose_tile_size([{"path": "one.dng"}] * frames, False, free)
                        self.assertEqual(chosen, edge)
                        self.assertGreater(G.estimate_tiled_mb(51, frames, chosen + G.GUIDE_FACTOR), budget)

    def test_tiled_estimate_covers_ironcore_peak_commit(self):
        for mp, measured in ((8.2, 1680), (36.2, 3105)):
            peak = G.estimate_tiled_mb(mp, 3, 2048)
            self.assertGreaterEqual(peak, measured)
            self.assertLess(peak, measured * 1.05)


class IronCoreTests(unittest.TestCase):
    def test_full_size_job_uses_tiles_and_records_why(self):
        from core import scheduler
        with tempfile.TemporaryDirectory() as d:
            bracket = tiff_bracket(d, height=900, width=1200)
            output = Path(d) / "out" / "f0_fused.jpg"
            conn = scheduler.connect(Path(d) / "jobs.db")
            settings = {"half_size": False, "align": False, "clahe_clip": 1.5, "saturation": 1.1,
                        "tile_size": 0, "overlap": 256}
            with conn:
                conn.execute("INSERT INTO jobs (bracket_files, status, output_path, created_at, settings) "
                             "VALUES (?, 'pending', ?, 'now', ?)",
                             (json.dumps([str(f["path"]) for f in bracket]), str(output), json.dumps(settings)))
            with patch("core.memory_guard.free_mb", return_value=G.RESERVE_MB + 180):
                scheduler.process_pending(conn)
            row = conn.execute("SELECT status, error, memory_note FROM jobs").fetchone()
            height, width = cv2.imread(str(output)).shape[:2]
            conn.close()
        self.assertEqual(row["status"], "complete", row["error"])
        self.assertEqual(row["memory_note"], G.TILED_NOTE)
        self.assertEqual((height, width), (900, 1200))


if __name__ == "__main__":
    unittest.main()
