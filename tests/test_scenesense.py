"""SceneSense (processing/scenesense.py + models/scenesense_net.py).

Rules and failure behaviour are tested on chosen probabilities. How often the network is
right is measured on labelled photos, which can't be committed: those tests skip
themselves where the local ADE20K folder is missing.
"""

import sqlite3
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from models import scenesense_net as N
from processing import scenesense as S

ROOT = Path(__file__).resolve().parents[1]
ADE = ROOT / "data" / "ade_subset"
NOISE = np.random.default_rng(0).integers(0, 256, (120, 160, 3), np.uint8)


def answering(p_exterior, **rooms):
    rooms = {**{r: 0.0 for r in N.ROOMS}, **{k.replace("_", "-"): v for k, v in rooms.items()}}
    return patch("models.scenesense_net.scene_probabilities", return_value=(p_exterior, rooms))


class DecisionTests(unittest.TestCase):
    def test_only_a_probable_side_is_answered(self):
        for p, expected in ((0.95, (True, 0.95)), (0.81, (True, 0.81)), (0.79, (False, 0.2)), (0.5, (False, 0.2)),
                            (0.21, (False, 0.2)), (0.1, (False, 0.9))):
            with self.subTest(p=p), answering(p):
                exterior, confidence = S.is_exterior(NOISE, db_path=None)
                self.assertEqual(exterior, expected[0])
                self.assertAlmostEqual(confidence, expected[1])

    def test_rooms_are_named_only_for_confident_interiors(self):
        with answering(0.02, kitchen=0.9):
            self.assertEqual(S.classify_scene(NOISE, db_path=None)[0], "kitchen")
        with answering(0.02, bedroom_living=0.7):
            self.assertEqual(S.classify_scene(NOISE, db_path=None)[0], "bedroom-living")
        with answering(0.02, kitchen=0.5, bathroom=0.5):
            self.assertEqual(S.classify_scene(NOISE, db_path=None), ("other", 0.2))
        with answering(0.5, kitchen=0.99):
            self.assertEqual(S.classify_scene(NOISE, db_path=None), ("other", 0.2))
        with answering(0.97, kitchen=0.99):
            self.assertEqual(S.classify_scene(NOISE, db_path=None)[0], "exterior")


class FailSafeTests(unittest.TestCase):
    def tearDown(self):
        N._loaded.clear()

    def test_missing_or_corrupt_weights_mean_unsure_never_exterior(self):
        with tempfile.TemporaryDirectory() as d:
            corrupt, missing = Path(d) / "corrupt.pt", Path(d) / "missing.pt"
            corrupt.write_bytes(b"not a checkpoint")
            for path in (corrupt, missing):
                with self.subTest(path=path.name), patch.object(N, "CHECKPOINT", path), \
                        patch.object(N, "FALLBACK", path), self.assertLogs(N.log):
                    self.assertEqual(S.is_exterior(NOISE, db_path=None), (False, 0.2))
                    self.assertEqual(S.classify_scene(NOISE, db_path=None), ("other", 0.2))

    def test_without_weights_no_sky_is_ever_replaced(self):
        from processing import aeroswap
        nowhere = Path("nowhere.pt")
        with patch.object(N, "CHECKPOINT", nowhere), patch.object(N, "FALLBACK", nowhere), self.assertLogs(N.log):
            verdict = aeroswap.scene_verdict(NOISE)
        self.assertIsNone(verdict)
        self.assertFalse(aeroswap.replace_sky(NOISE, verdict, prob=np.ones((120, 160), np.float32)).applied)


class NetworkTests(unittest.TestCase):
    """The committed weights."""

    def test_probabilities_are_valid_and_repeatable(self):
        first, second = N.scene_probabilities(NOISE), N.scene_probabilities(NOISE)
        self.assertEqual(first, second)
        self.assertTrue(0 <= first[0] <= 1)
        self.assertAlmostEqual(sum(first[1].values()), 1.0, places=5)

    def test_same_answer_for_uint8_uint16_and_float(self):
        answer = S._probabilities(NOISE)[0]
        self.assertAlmostEqual(S._probabilities(NOISE.astype(np.uint16) * 257)[0], answer, places=3)
        self.assertAlmostEqual(S._probabilities(NOISE.astype(np.float32) / 255)[0], answer, places=3)

    def test_featureless_and_extreme_shapes_do_not_crash(self):
        for shape in ((10, 10, 3), (30, 2000, 3), (2000, 30, 3)):
            for value in (0, 128, 255):
                S.classify_scene(np.full(shape, value, np.uint8), db_path=None)

    def test_default_is_v4_and_the_older_ones_still_load(self):
        self.assertEqual((N.CHECKPOINT, N.FALLBACK), (N.V4_CHECKPOINT, N.V3_CHECKPOINT))
        for path in (N.V1_CHECKPOINT, N.V3_CHECKPOINT, N.V4_CHECKPOINT):
            self.assertIsNotNone(N.scene_probabilities(NOISE, checkpoint=path), path.name)

    def test_v3_answers_when_the_v4_file_cannot_be_used(self):
        with patch.object(N, "CHECKPOINT", Path("nowhere.pt")), self.assertLogs(N.log):
            answer = N.scene_probabilities(NOISE)
        N._loaded.pop(Path("nowhere.pt"))
        self.assertEqual(answer, N.scene_probabilities(NOISE, checkpoint=N.V3_CHECKPOINT))

    def test_an_answer_takes_far_less_than_a_second(self):
        N.scene_probabilities(NOISE)                  # loading the file is not part of it
        start = time.perf_counter()
        N.scene_probabilities(NOISE)
        self.assertLess(time.perf_counter() - start, 1.0)

    def test_weights_file_holds_everything_so_nothing_is_downloaded(self):
        N._loaded.clear()
        with patch("torch.hub.load_state_dict_from_url", side_effect=AssertionError("download")):
            self.assertIsNotNone(N.scene_probabilities(NOISE))

    @unittest.skipUnless((ADE / "subset.txt").exists(), "local ADE20K photos not present")
    def test_labelled_photos_kept_out_of_training(self):
        from models.train_scenesense import INTERIOR
        wrong, total = [], 0
        rows = [line.split() for line in (ADE / "subset.txt").read_text().splitlines()]
        for image_id, category, split in rows:
            if split != "val" or not (ADE / f"{image_id}.jpg").exists():
                continue
            exterior, confidence = S.is_exterior(cv2.imread(str(ADE / f"{image_id}.jpg")), db_path=None)
            total += 1
            if confidence >= 0.5 and exterior == (category in INTERIOR):
                wrong.append((image_id, category))
        self.assertGreater(total, 300)
        self.assertLess(len(wrong) / total, 0.03, wrong)


class DetailTests(unittest.TestCase):
    """The more specific type, which is only shown."""

    def test_it_has_to_fit_the_main_type_and_be_sure(self):
        self.assertEqual(N.detail_shown("bedroom-living", {"bedroom": .92, "living room": .05}), ("bedroom", .92))
        self.assertIsNone(N.detail_shown("bedroom-living", {"bedroom": .59, "living room": .3}))
        self.assertIsNone(N.detail_shown("kitchen", {"bedroom": .99}))
        self.assertIsNone(N.detail_shown("exterior", {"corridor": .99}))
        self.assertIsNone(N.detail_shown("bedroom-living", {"stairs": .7, "bedroom": .3}))    # not its second choice
        self.assertIsNone(N.detail_shown("other", {}))
        fitting = [t for types in N.DETAIL_FITS.values() for t in types]
        self.assertEqual(len(fitting), len(set(fitting)))                 # each type belongs to one main type
        self.assertEqual(set(N.DETAIL_FITS), {"kitchen", "bathroom", "bedroom-living", "other", "exterior"})

    def test_the_layer_answers_with_the_types_it_was_taught(self):
        N.scene_probabilities(NOISE)
        detail = N.scene_detail(NOISE)
        self.assertEqual(set(detail), {t for types in N.DETAIL_FITS.values() for t in types})
        self.assertTrue(0 <= sum(detail.values()) <= 1.0001)              # the rest is "something else"
        self.assertEqual(detail, N.scene_detail(NOISE))

    def test_no_answer_without_its_file_or_with_another_network(self):
        N.scene_probabilities(NOISE)
        with patch.object(N, "DETAIL_CHECKPOINT", Path("nowhere_detail.pt")), self.assertLogs(N.log):
            self.assertEqual(N.scene_detail(NOISE), {})
        N._loaded.pop(Path("nowhere_detail.pt"))
        N.scene_probabilities(NOISE, checkpoint=N.V3_CHECKPOINT)
        with patch.object(N, "CHECKPOINT", N.V3_CHECKPOINT):
            self.assertEqual(N.scene_detail(NOISE), {})

    def test_the_main_answer_is_the_same_with_and_without_it(self):
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "scenes.db"
            alone = S.classify_scene(NOISE, db_path=None)
            self.assertEqual(S.classify_scene(NOISE, source=Path(d) / "a.jpg", db_path=db), alone)
            self.assertEqual(S.saved_detail(Path(d) / "a.jpg", db), {})       # another name than the logged one
            for problem in ({"return_value": {"bedroom": 1.0}}, {"side_effect": RuntimeError("no memory")}):
                with patch.object(N, "scene_detail", **problem):
                    self.assertEqual(S.classify_scene(NOISE, source=(Path(d) / "a.jpg").resolve(), db_path=db), alone)
                self.assertEqual(S.saved_detail(Path(d) / "a.jpg", db), problem.get("return_value", {}))
            self.assertEqual(S.saved_detail(Path(d) / "b.jpg", db), {})
            self.assertEqual(S.saved_detail("a.jpg", Path(d) / "none.db"), {})


class LoggingTests(unittest.TestCase):
    def test_each_call_logs_one_row_with_its_label(self):
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "scenes.db"
            with answering(0.95):
                S.is_exterior(NOISE, source="ext.jpg", db_path=db)
            with answering(0.05, kitchen=0.9):
                S.classify_scene(NOISE, source="int.jpg", db_path=db)
            with closing(sqlite3.connect(db)) as conn:   # closing(): `with connect()` alone never closes
                rows = conn.execute("SELECT source, call, label FROM scene_classifications ORDER BY id").fetchall()
        self.assertEqual(rows, [("ext.jpg", "is_exterior", "exterior"), ("int.jpg", "classify_scene", "kitchen")])


if __name__ == "__main__":
    unittest.main()
