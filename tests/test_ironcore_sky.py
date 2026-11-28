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


def queue_job(conn, files, output, replace_sky):
    settings = {"half_size": False, "align": False, "clahe_clip": 1.5, "saturation": 1.1,
                "tile_size": 0, "overlap": 256, "replace_sky": replace_sky}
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
        row, _, _ = self._run(True, SimpleNamespace(applied=True, reason=None))
        self.assertEqual(row["sky_result"], "replaced")

    def test_no_sky_jobs_never_call_aeroswap(self):
        row, step, exists = self._run(False, SimpleNamespace(applied=True, reason=None))
        self.assertEqual(row["status"], "complete", row["error"])
        self.assertIsNone(row["sky_result"])
        self.assertEqual(step.call_count, 0)
        self.assertTrue(exists)


if __name__ == "__main__":
    unittest.main()
