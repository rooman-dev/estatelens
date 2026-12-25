"""Labelling rules for SceneSense training data from more than one dataset, and the scoring helper."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from eval.scenesense_eval import verdict
from models.prepare_places import EXTERIORS, INTERIORS, ade_name
from models.train_scenesense import INTERIOR, ROOM_OF, load_rows


class LabelRuleTests(unittest.TestCase):
    def test_places_names_are_written_like_ade20k(self):
        self.assertEqual(ade_name("/a/apartment_building/outdoor"), "apartment_building_outdoor")
        self.assertEqual(ade_name("/k/kitchen"), "kitchen")
        self.assertEqual(ade_name("garage/indoor"), "garage_indoor")
        self.assertEqual(ade_name("swimming_pool/outdoor"), "swimming_pool_outdoor")

    def test_every_places_interior_is_taught_as_interior(self):
        """A name missing from INTERIOR would silently be taught as an exterior."""
        self.assertEqual(sorted(ade_name(c) for c in INTERIORS if ade_name(c) not in INTERIOR), [])

    def test_no_places_exterior_is_taught_as_interior(self):
        self.assertEqual(sorted(ade_name(c) for c in EXTERIORS if ade_name(c) in INTERIOR), [])

    def test_room_types_only_for_interiors(self):
        self.assertTrue(set(ROOM_OF) <= INTERIOR)


class HouseRoomTests(unittest.TestCase):
    def test_indoor67_categories_are_house_rooms_taught_as_interiors(self):
        from models.prepare_indoor67 import NAMES
        from models.train_scenesense import HOME_ROOMS
        self.assertEqual(sorted(n for n in NAMES.values() if n not in INTERIOR or n not in HOME_ROOMS), [])

    def test_house_rooms_are_interiors_and_include_every_named_room(self):
        from models.train_scenesense import HOME_ROOMS
        self.assertTrue(HOME_ROOMS <= INTERIOR)
        self.assertTrue(set(ROOM_OF) <= HOME_ROOMS)
        for not_a_house_room in ("office", "classroom", "conference_room", "lobby", "waiting_room"):
            self.assertNotIn(not_a_house_room, HOME_ROOMS)

    def test_base_mode_keeps_inside_outside_exactly_and_retrains_rooms(self):
        import argparse
        import numpy as np
        import torch
        from models import train_scenesense as T
        rng = np.random.default_rng(0)
        base = {"mean": torch.zeros(576), "std": torch.ones(576), "scene_w": torch.randn(576, 2),
                "scene_b": torch.randn(2), "room_w": torch.zeros(576, 4), "room_b": torch.zeros(4),
                "rooms": ["kitchen", "bathroom", "bedroom-living", "other"], "backbone": {"w": torch.ones(2)}}
        categories = ["kitchen", "bathroom", "bedroom", "dining_room", "office"] * 6
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            torch.save(base, folder / "base.pt")
            (folder / "indoor.txt").write_text("".join(f"p{i} {c} train\n" for i, c in enumerate(categories)))
            for i in range(len(categories)):
                (folder / f"p{i}.jpg").write_bytes(b"x")
            seen = []

            def fake_embed(backbone, f, rows, cache_name):
                seen.extend(c for _, c in rows)
                return [i for i, _ in rows], [c for _, c in rows], [rng.normal(size=(4, 576)) for _ in rows]

            args = argparse.Namespace(folders=[folder], base=folder / "base.pt", save=True, out=folder / "out.pt")
            with patch.object(T, "embed_folder", fake_embed):
                T.rooms_only(args, backbone=None)
            out = torch.load(folder / "out.pt", weights_only=True)
        self.assertNotIn("office", seen)                                   # not a house room: left out
        for key in ("mean", "std", "scene_w", "scene_b"):
            self.assertTrue(torch.equal(out[key], base[key]), key)
        self.assertFalse(torch.equal(out["room_w"], base["room_w"]))


class LoadRowsTests(unittest.TestCase):
    def test_split_and_missing_photos(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "places.txt").write_text("a kitchen train\nb house test\nc bathroom train\n\n")
            (folder / "a.jpg").write_bytes(b"x")
            (folder / "b.jpg").write_bytes(b"x")            # c.jpg is missing: c must be skipped
            self.assertEqual(load_rows(folder), [("a", "kitchen")])
            self.assertEqual(load_rows(folder, "test"), [("b", "house")])


class VerdictTests(unittest.TestCase):
    def test_matches_aeroswap_scene_verdict(self):
        from processing import aeroswap as A
        for p in (None, 0.0, 0.1, 0.2, 0.5, 0.79, 0.8, 0.95, 1.0):
            with patch("processing.scenesense._probabilities", return_value=(p, {})):
                self.assertEqual(verdict(p), A.scene_verdict(None), p)


if __name__ == "__main__":
    unittest.main()
