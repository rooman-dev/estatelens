"""LumaMerge de-ghosting (processing/lumamerge.py remove_ghosts), on the synthetic bracket of eval/ghost_check.py."""

import unittest

import numpy as np

from eval import ghost_check as G
from processing import lumamerge as L


class DeghostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = G.run()

    def test_ghosts_are_mostly_removed(self):
        r = self.report
        self.assertGreater(r["ghost_before"], 10)                 # the test bracket really ghosts
        self.assertLess(r["ghost_after"], 0.4 * r["ghost_before"])

    def test_nothing_changes_when_nothing_moved(self):
        self.assertEqual(self.report["still_changed_px"], 0)

    def test_leftover_misalignment_is_not_mistaken_for_movement(self):
        self.assertEqual(self.report["shifted_1px_changed_px"], 0)

    def test_reference_frame_is_never_changed(self):
        scene = G.radiance()
        frames = [G.photograph(G.with_object(scene, x), e, seed=k) for k, (x, e) in enumerate(zip(G.OBJECT_X, G.EXPOSURES))]
        result = L.remove_ghosts(frames)
        self.assertIs(result.images[1], frames[1])
        self.assertEqual(result.fractions[1], 0.0)

    def test_dark_frame_movement_is_found_too(self):
        """Differences in an underexposed frame are small in absolute terms; they must still count."""
        self.assertGreater(self.report["replaced"][0], 0.05)

    def test_a_frame_that_changed_too_much_is_left_alone_and_reported(self):
        scene = G.radiance()
        other = G.radiance(seed=5)[::-1].copy()                  # a different picture, not movement
        frames = [G.photograph(other, 0.25, 1), G.photograph(scene, 1.0, 2), G.photograph(scene, 4.0, 3)]
        result = L.remove_ghosts(frames)
        self.assertIn(0, result.skipped)
        self.assertIs(result.images[0], frames[0])
        self.assertIsNotNone(result.note)

    def test_intensity_mapping_recovers_a_known_curve(self):
        rng = np.random.default_rng(0)
        source = rng.uniform(0, 200, 20000).astype(np.float32)
        target = np.clip(source * 1.6 + 5, 0, 255)
        x, y = L.intensity_mapping(source, target)
        self.assertLess(np.abs(np.interp([20, 80, 140], x, y) - [37, 133, 229]).max(), 2.0)

    def test_noise_estimate_ignores_shading_and_matches_known_noise(self):
        rng = np.random.default_rng(1)
        ramp = 100 + np.linspace(0, 60, 300, dtype=np.float32)[None, :, None]
        for sigma in (2.0, 6.0):
            image = (ramp + rng.normal(0, sigma, (300, 300, 3))).astype(np.float32)
            self.assertAlmostEqual(L._noise_sigma(image), sigma, delta=0.1 * sigma)


if __name__ == "__main__":
    unittest.main()
