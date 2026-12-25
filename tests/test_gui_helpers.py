"""Small GUI helpers that turn pipeline results into list-row text (no window is created)."""

import unittest

from ui.main_window import straighten_note


class StraightenNoteTests(unittest.TestCase):
    def test_every_truevertical_outcome_has_plain_words(self):
        cases = {
            "perspective 6.7 deg": "straightened 6.7°",
            "no perspective (already vertical)": "already straight",
            "no perspective (correction too large (16.6 deg); likely wrong lines)":
                "not straightened: lines unreliable",
            "no perspective (correction made lines less vertical (0.00 -> 0.77 deg); kept original)":
                "not straightened: would make it worse",
            "no perspective (correction could not be checked: no lines found afterwards)":
                "not straightened: couldn't verify",
            "no perspective (too few near-vertical lines (2))": "not straightened: too few lines",
            "no perspective (too few lines agree on a vanishing point (3))": "not straightened: too few lines",
            None: "not straightened",
        }
        for note, text in cases.items():
            with self.subTest(note=note):
                self.assertEqual(straighten_note(note), text)

    def test_the_direction_is_the_one_the_slider_shows(self):
        self.assertEqual(straighten_note("perspective 6.6 deg", -6.6), "straightened -6.6°")
        self.assertEqual(straighten_note("perspective -3.0 deg by hand", -3.0), "straightened -3.0° by hand")
        self.assertEqual(straighten_note("perspective 6.6 deg", 6.6), "straightened 6.6°")


if __name__ == "__main__":
    unittest.main()
