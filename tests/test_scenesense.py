"""SceneSense (processing/scenesense.py): interior / exterior / unsure on scenes with a clear answer.

Room types (kitchen, bathroom, ...) are not asserted: on real photos they were wrong
(non-kitchens called 'kitchen'), so there is no behaviour to pin down yet.
"""

import sqlite3
import tempfile
from contextlib import closing
import unittest
from pathlib import Path

import cv2
import numpy as np

from processing.scenesense import classify_scene, is_exterior

H, W = 480, 640


def exterior_scene(sky_rows=200, seed=0):
    """Bright smooth blue sky above blocky ground texture (survives SceneSense's blur) and houses. BGR."""
    rng = np.random.default_rng(seed)
    img = np.zeros((H, W, 3), np.float32)
    y = np.linspace(0, 1, sky_rows)[:, None]
    img[:sky_rows] = np.array([235, 190, 120]) * (1 - y[..., None] * 0.15)
    coarse = cv2.resize(rng.normal(0, 1, ((H - sky_rows) // 6, W // 6)).astype(np.float32),
                        (W, H - sky_rows), interpolation=cv2.INTER_NEAREST)
    img[sky_rows:] = np.array([60, 110, 70]) + 45 * coarse[..., None]
    for x in range(40, W, 90):
        cv2.rectangle(img, (x, sky_rows + 10), (x + 50, sky_rows + 150), (80, 85, 120), -1)
        cv2.rectangle(img, (x + 10, sky_rows + 40), (x + 22, sky_rows + 60), (40, 40, 40), -1)
    return np.clip(img, 0, 255).astype(np.uint8)


def interior_scene(seed=0):
    """Darker smooth ceiling over brighter walls with door frames and horizontal lines. BGR."""
    rng = np.random.default_rng(seed)
    img = np.zeros((H, W, 3), np.float32)
    img[:150] = 110
    img[150:] = 185 + rng.normal(0, 3, (H - 150, W, 3))
    for x in range(60, W, 100):
        cv2.line(img, (x, 150), (x, H - 1), (60, 60, 60), 3)
    cv2.line(img, (0, 150), (W - 1, 150), (70, 70, 70), 3)
    for yy in range(250, H, 80):
        cv2.line(img, (0, yy), (W - 1, yy), (90, 90, 90), 2)
    return np.clip(img, 0, 255).astype(np.uint8)


class ExteriorDecisionTests(unittest.TestCase):
    def test_clear_exterior_is_confident_exterior(self):
        for rows in (150, 200, 260):            # sky covering ~30-55% of the frame
            with self.subTest(sky_rows=rows):
                exterior, confidence = is_exterior(exterior_scene(rows), db_path=None)
                self.assertTrue(exterior)
                self.assertGreaterEqual(confidence, 0.5)
                self.assertEqual(classify_scene(exterior_scene(rows), db_path=None)[0], "exterior")

    def test_room_with_ceiling_is_confident_interior(self):
        exterior, confidence = is_exterior(interior_scene(), db_path=None)
        self.assertFalse(exterior)
        self.assertGreaterEqual(confidence, 0.5)      # a clear decision, not 'unsure'

    def test_featureless_frame_is_unsure_not_exterior(self):
        """Fail safe: no evidence either way must not unlock sky replacement."""
        self.assertEqual(is_exterior(np.full((H, W, 3), 128, np.uint8), db_path=None), (False, 0.2))
        self.assertEqual(classify_scene(np.full((H, W, 3), 128, np.uint8), db_path=None), ("other", 0.2))

    def test_same_answer_for_uint8_uint16_and_float(self):
        for scene in (exterior_scene(), interior_scene()):
            answer = is_exterior(scene, db_path=None)
            self.assertEqual(is_exterior(scene.astype(np.uint16) * 257, db_path=None), answer)
            self.assertEqual(is_exterior(scene.astype(np.float32) / 255, db_path=None), answer)


class LoggingTests(unittest.TestCase):
    def test_each_call_logs_one_row_with_its_label(self):
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "scenes.db"
            is_exterior(exterior_scene(), source="ext.jpg", db_path=db)
            classify_scene(interior_scene(), source="int.jpg", db_path=db)
            with closing(sqlite3.connect(db)) as conn:   # closing(): `with connect()` alone never closes
                rows = conn.execute("SELECT source, call, label FROM scene_classifications ORDER BY id").fetchall()
        self.assertEqual(rows[0], ("ext.jpg", "is_exterior", "exterior"))
        self.assertEqual(rows[1][:2], ("int.jpg", "classify_scene"))
        self.assertEqual(len(rows), 2)


if __name__ == "__main__":
    unittest.main()
