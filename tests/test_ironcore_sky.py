"""IronCore (core/scheduler.py) with AeroSwap's sky step: schema, recording, and opting out.

The sky step itself is replaced by a stand-in here; AeroSwap's own behaviour is
tested in test_aeroswap_replace.py and on real photos.
"""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from core import scheduler


def write_bracket(folder):
    """Three 16-bit TIFF exposures of a simple scene; returns their paths."""
    y, x = np.mgrid[:96, :128]
    scene = np.dstack([40 + x, 60 + y, 90 + 0.5 * x]).astype(np.float32)
    paths = []
    for name, scale in (("a", 0.5), ("b", 1.0), ("c", 1.8)):
        img16 = (np.clip(scene * scale, 0, 255) / 255 * 65535).astype(np.uint16)
        path = Path(folder) / f"{name}.tif"
        cv2.imwrite(str(path), img16)
        paths.append(str(path))
    return paths


def queue_job(conn, files, output, replace_sky, web_export=False):
    settings = {"half_size": False, "align": False, "clahe_clip": 1.5, "saturation": 1.1,
                "tile_size": 0, "overlap": 256, "replace_sky": replace_sky, "web_export": web_export}
    with conn:
        conn.execute("INSERT INTO jobs (bracket_files, status, output_path, created_at, settings) "
                     "VALUES (?, 'pending', ?, ?, ?)", (json.dumps(files), str(output), "now", json.dumps(settings)))


class SchemaTests(unittest.TestCase):
    def test_old_database_gains_sky_result_column(self):
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "old.db"
            old = sqlite3.connect(db)
            old.execute("CREATE TABLE jobs (job_id INTEGER PRIMARY KEY AUTOINCREMENT, bracket_files TEXT NOT NULL "
                        "UNIQUE, status TEXT NOT NULL, output_path TEXT NOT NULL, created_at TEXT NOT NULL, "
                        "settings TEXT NOT NULL, error TEXT, wall_seconds REAL, peak_memory_mb REAL)")
            old.commit()
            old.close()
            conn = scheduler.connect(db)
            columns = {r["name"] for r in conn.execute("PRAGMA table_info(jobs)")}
            conn.close()
            self.assertIn("sky_result", columns)
            self.assertIn("web_result", columns)


class SkyStepTests(unittest.TestCase):
    def _run(self, replace_sky, fake_result):
        with tempfile.TemporaryDirectory() as d:
            files = write_bracket(d)
            output = Path(d) / "out" / "a_fused.jpg"
            conn = scheduler.connect(Path(d) / "jobs.db")
            queue_job(conn, files, output, replace_sky)
            with patch("processing.aeroswap.sky_step", return_value=fake_result) as step:
                scheduler.process_pending(conn)
            row = conn.execute("SELECT status, error, sky_result FROM jobs").fetchone()
            exists = output.exists()
            conn.close()
            return row, step, exists

    def test_skipped_sky_reason_is_recorded(self):
        row, step, exists = self._run(True, SimpleNamespace(applied=False, reason="too little sky (0.0%)"))
        self.assertEqual(row["status"], "complete", row["error"])
        self.assertEqual(row["sky_result"], "too little sky (0.0%)")
        self.assertEqual(step.call_count, 1)
        self.assertTrue(exists)

    def test_replaced_sky_is_recorded(self):
        row, _, _ = self._run(True, SimpleNamespace(applied=True, reason=None, image=np.zeros((96, 128, 3), np.uint8)))
        self.assertEqual(row["sky_result"], "replaced")

    def test_no_sky_jobs_never_call_aeroswap(self):
        row, step, exists = self._run(False, SimpleNamespace(applied=True, reason=None, image=np.zeros((96, 128, 3), np.uint8)))
        self.assertEqual(row["status"], "complete", row["error"])
        self.assertIsNone(row["sky_result"])
        self.assertEqual(step.call_count, 0)
        self.assertTrue(exists)


class WebExportTests(unittest.TestCase):
    """The web step runs for real here (DataShield), with or without ExifTool installed."""

    def _run(self, web_export):
        with tempfile.TemporaryDirectory() as d:
            files = write_bracket(d)
            output = Path(d) / "out" / "a_fused.jpg"
            conn = scheduler.connect(Path(d) / "jobs.db")
            queue_job(conn, files, output, replace_sky=False, web_export=web_export)
            scheduler.process_pending(conn)
            row = conn.execute("SELECT status, error, web_result FROM jobs").fetchone()
            web = output.parent / "web" / "a_fused_web.jpg"
            info = (row["status"], row["error"], row["web_result"], web.exists(),
                    None if not web.exists() else cv2.imread(str(web)).shape[:2],
                    cv2.imread(str(output)).shape[:2])
            conn.close()
            return info

    def test_web_copy_written_and_recorded(self):
        status, error, web_result, exists, web_size, out_size = self._run(True)
        self.assertEqual(status, "complete", error)
        self.assertTrue(exists)
        self.assertEqual(web_size, out_size)          # small image: never enlarged, same size
        self.assertTrue(web_result.startswith("web "), web_result)

    def test_no_web_jobs_write_no_web_copy(self):
        status, error, web_result, exists, _, _ = self._run(False)
        self.assertEqual(status, "complete", error)
        self.assertFalse(exists)
        self.assertIsNone(web_result)


class ToneSyncTests(unittest.TestCase):
    def test_tone_result_recorded_and_untoned_kept_for_corrected_jobs(self):
        from processing import tonesync
        from tests.test_tonesync import room
        with tempfile.TemporaryDirectory() as d:
            conn = scheduler.connect(Path(d) / "jobs.db")
            outputs = []
            for k, level in enumerate((0.55, 0.7, 0.85)):
                out = Path(d) / f"room{k}_fused.jpg"
                cv2.imwrite(str(out), room(level, seed=k))
                outputs.append(out)
                with conn:
                    conn.execute("INSERT INTO jobs (bracket_files, status, output_path, created_at, settings) "
                                 "VALUES (?, 'complete', ?, 'now', '{}')", (json.dumps([str(out)] * 3), str(out)))
            scheduler.tone_sync_completed(conn, web_export=False)
            notes = [r["tone_result"] for r in conn.execute("SELECT tone_result FROM jobs ORDER BY job_id")]
            untoned = [tonesync.untoned_path(o).exists() for o in outputs]
            conn.close()
        self.assertTrue(all(n.startswith("tone ") for n in notes), notes)
        self.assertEqual(untoned, [n.startswith("tone matched") for n in notes])

    def test_old_database_gains_tone_result_column(self):
        with tempfile.TemporaryDirectory() as d:
            conn = scheduler.connect(Path(d) / "jobs.db")
            columns = {r["name"] for r in conn.execute("PRAGMA table_info(jobs)")}
            conn.close()
        self.assertIn("tone_result", columns)


if __name__ == "__main__":
    unittest.main()
