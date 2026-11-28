"""Bracket grouping (ChromaRaw, currently in core/prototype.py): known inputs, known groups.

The rules being checked, from group_brackets():
  * a frame joins the current bracket if it starts within GAP_SECONDS (30 s) of the
    END of the previous exposure (start time + exposure time);
  * but once the current bracket has BRACKET_SIZE (3) frames, a gap longer than
    BETWEEN_BRACKETS_GAP_SECONDS (10 s) starts a new bracket;
  * clusters with fewer than 3 frames are dropped with a warning;
  * if any frame has no timestamp, frames are chunked in threes by filename.
"""

import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from core import prototype
from core.prototype import group_brackets

T0 = datetime(2026, 1, 1, 12, 0, 0)


def frame(name, seconds, exposure=0.01):
    return {"path": Path(name), "timestamp": T0 + timedelta(seconds=seconds), "exposure": exposure}


def names(brackets):
    return [[f["path"].name for f in bracket] for bracket in brackets]


# EXIF DateTimeOriginal and ExposureTime of the 15 Olympus E-M1 Mark II frames used
# in the 28 Nov 2026 review, copied from the files. Each frame also had a camera JPEG,
# which find_frames() drops. The images themselves are not committed.
REAL_SHOOT = [
    ("_9200962.ORF", "2026:09:20 16:52:19", 1 / 100),
    ("_9200963.ORF", "2026:09:20 16:52:19", 1 / 400),
    ("_9200964.ORF", "2026:09:20 16:52:19", 1 / 25),
    ("9220962.ORF", "2026:09:22 11:13:02", 1 / 800),
    ("9220963.ORF", "2026:09:22 11:13:02", 1 / 3200),
    ("9220964.ORF", "2026:09:22 11:13:02", 1 / 200),
    ("9220965.ORF", "2026:09:22 11:13:21", 1 / 160),
    ("9220966.ORF", "2026:09:22 11:13:21", 1 / 640),
    ("9220967.ORF", "2026:09:22 11:13:21", 1 / 40),
    ("9220968.ORF", "2026:09:22 11:14:04", 1 / 2500),
    ("9220969.ORF", "2026:09:22 11:14:04", 1 / 8000),
    ("9220970.ORF", "2026:09:22 11:14:04", 1 / 640),
    ("9220971.ORF", "2026:09:22 11:14:31", 1 / 800),
    ("9220972.ORF", "2026:09:22 11:14:31", 1 / 3200),
    ("9220973.ORF", "2026:09:22 11:14:31", 1 / 200),
]


def real_frames():
    return [{"path": Path(n), "timestamp": datetime.strptime(t, "%Y:%m:%d %H:%M:%S"), "exposure": e}
            for n, t, e in REAL_SHOOT]


class RealShootTests(unittest.TestCase):
    def test_fifteen_frames_make_five_three_shot_brackets(self):
        brackets, warnings = group_brackets(real_frames())
        self.assertEqual(names(brackets), [
            ["_9200962.ORF", "_9200963.ORF", "_9200964.ORF"],
            ["9220962.ORF", "9220963.ORF", "9220964.ORF"],
            ["9220965.ORF", "9220966.ORF", "9220967.ORF"],
            ["9220968.ORF", "9220969.ORF", "9220970.ORF"],
            ["9220971.ORF", "9220972.ORF", "9220973.ORF"],
        ])
        self.assertEqual(warnings, [])

    def test_thirty_second_window_alone_would_merge_this_shoot(self):
        """The 19 s and 27 s gaps in this shoot are inside the 30 s window. Only the
        10 s between-brackets rule separates them; with it disabled, pairs merge."""
        with patch.object(prototype, "BETWEEN_BRACKETS_GAP_SECONDS", float("inf")):
            brackets, _ = group_brackets(real_frames())
        self.assertEqual([len(b) for b in brackets], [3, 6, 6])


class GapRuleTests(unittest.TestCase):
    def test_gap_over_ten_seconds_after_full_bracket_splits(self):
        frames = [frame(n, 0) for n in ("a1", "a2", "a3")] + [frame(n, 11) for n in ("b1", "b2", "b3")]
        brackets, warnings = group_brackets(frames)
        self.assertEqual(names(brackets), [["a1", "a2", "a3"], ["b1", "b2", "b3"]])
        self.assertEqual(warnings, [])

    def test_brackets_ten_seconds_apart_with_repeated_exposures_are_split(self):
        """Was a known weakness (merged into one 6-frame bracket). Fixed: the second
        bracket repeats the first one's exposures, which never happens within a bracket."""
        frames = [frame(n, 0) for n in ("a1", "a2", "a3")] + [frame(n, 10) for n in ("b1", "b2", "b3")]
        brackets, warnings = group_brackets(frames)
        self.assertEqual(names(brackets), [["a1", "a2", "a3"], ["b1", "b2", "b3"]])
        self.assertEqual(warnings, [])

    def test_frames_29_seconds_apart_stay_in_one_bracket(self):
        frames = [frame("a1", 0, 0), frame("a2", 29, 0), frame("a3", 58, 0)]
        brackets, _ = group_brackets(frames)
        self.assertEqual(names(brackets), [["a1", "a2", "a3"]])

    def test_frames_31_seconds_apart_are_dropped_with_warnings(self):
        frames = [frame("a1", 0, 0), frame("a2", 31, 0), frame("a3", 32, 0)]
        brackets, warnings = group_brackets(frames)
        self.assertEqual(brackets, [])
        self.assertEqual(warnings, [
            "incomplete bracket skipped (1 of at least 3): a1",
            "incomplete bracket skipped (2 of at least 3): a2, a3",
        ])

    def test_gap_is_measured_from_end_of_long_exposure(self):
        """A 30 s exposure starting at t=0 ends at t=30, so a frame at t=55 is 25 s later."""
        frames = [frame("a1", 0, 30.0), frame("a2", 55, 1.0), frame("a3", 57, 0.5)]
        brackets, _ = group_brackets(frames)
        self.assertEqual(names(brackets), [["a1", "a2", "a3"]])


def auto(name, seconds, exposure, bias):
    return {"path": Path(name), "timestamp": T0 + timedelta(seconds=seconds), "exposure": exposure,
            "f_number": 8.0, "iso": 200, "bias": bias}


class BackToBackTests(unittest.TestCase):
    """Brackets shot within seconds of each other (the 10 s rule can't separate them)."""

    def test_auto_brackets_split_on_restarting_compensation_even_after_re_metering(self):
        # Second room is darker: every shutter differs, but the 0/-2/+2 pattern restarts.
        frames = [auto("a1", 0, 1 / 60, 0), auto("a2", 0, 1 / 250, -2), auto("a3", 1, 1 / 15, 2),
                  auto("b1", 3, 1 / 30, 0), auto("b2", 3, 1 / 125, -2), auto("b3", 4, 1 / 8, 2)]
        self.assertEqual(names(group_brackets(frames)[0]), [["a1", "a2", "a3"], ["b1", "b2", "b3"]])

    def test_five_shot_auto_bracket_stays_whole(self):
        frames = [auto(f"a{i}", i // 2, 1 / (60 * 2 ** b), b) for i, b in enumerate((0, -2, -1, 1, 2))]
        self.assertEqual([len(b) for b in group_brackets(frames)[0]], [5])

    def test_manual_brackets_split_on_repeated_exposure_settings(self):
        # Manual bracketing leaves compensation at 0, so the exposure settings decide.
        exposures = (1 / 60, 1 / 250, 1 / 15)
        frames = ([auto(f"a{i}", i, e, 0) for i, e in enumerate(exposures)]
                  + [auto(f"b{i}", 5 + i, e, 0) for i, e in enumerate(exposures)])
        self.assertEqual(names(group_brackets(frames)[0]), [["a0", "a1", "a2"], ["b0", "b1", "b2"]])

    def test_remaining_limit_different_manual_exposures_close_together_still_merge(self):
        """Documents what is still NOT handled: no compensation pattern, all-different
        exposures, under 10 s apart. Nothing in the files separates these brackets."""
        frames = ([auto(f"a{i}", i, e, None) for i, e in enumerate((1 / 60, 1 / 250, 1 / 15))]
                  + [auto(f"b{i}", 5 + i, e, None) for i, e in enumerate((1 / 30, 1 / 125, 1 / 8))])
        self.assertEqual([len(b) for b in group_brackets(frames)[0]], [6])


class JpegWarningTests(unittest.TestCase):
    def test_jpeg_only_bracket_is_flagged_but_raw_or_mixed_is_not(self):
        def bracket(*names):
            return [{"path": Path(n)} for n in names]
        self.assertTrue(prototype.is_jpeg_only(bracket("a.JPG", "b.jpg", "c.jpeg")))
        self.assertFalse(prototype.is_jpeg_only(bracket("a.ORF", "b.ORF", "c.ORF")))
        self.assertFalse(prototype.is_jpeg_only(bracket("a.JPG", "b.ORF", "c.JPG")))
        self.assertFalse(prototype.is_jpeg_only(bracket("a.tif", "b.tif", "c.tif")))
        self.assertFalse(prototype.is_jpeg_only([]))


class EdgeCaseTests(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(group_brackets([]), ([], []))

    def test_leading_two_frame_cluster_is_dropped(self):
        frames = [frame("a1", 0), frame("a2", 0)] + [frame(n, 100) for n in ("x", "y", "z")]
        brackets, warnings = group_brackets(frames)
        self.assertEqual(names(brackets), [["x", "y", "z"]])
        self.assertEqual(warnings, ["incomplete bracket skipped (2 of at least 3): a1, a2"])

    def test_missing_timestamps_fall_back_to_filename_order(self):
        frames = [{"path": Path(n), "timestamp": None, "exposure": None} for n in "eadbcgf"]
        brackets, warnings = group_brackets(frames)
        self.assertEqual(names(brackets), [["a", "b", "c"], ["d", "e", "f"]])
        self.assertEqual(warnings, ["some files have no EXIF timestamp; grouping by filename order, "
                                    "3 frames per bracket", "incomplete bracket skipped (1 of 3): g"])

    def test_without_timestamps_the_user_sets_frames_per_bracket(self):
        """Nothing in the files marks bracket boundaries, so 5- and 7-shot brackets need the user's count."""
        frames = [{"path": Path(f"f{k:02d}.tif"), "timestamp": None, "exposure": None} for k in range(14)]
        for size, expected in ((5, [5, 5]), (7, [7, 7]), (3, [3, 3, 3, 3])):
            with self.subTest(size=size):
                brackets, warnings = group_brackets(frames, frames_per_bracket=size)
                self.assertEqual([len(b) for b in brackets], expected)
                self.assertIn(f"{size} frames per bracket", warnings[0])

    def test_frames_per_bracket_is_ignored_when_timestamps_exist(self):
        # A real 5-shot bracket: five different exposures, timestamps present.
        frames = [frame(f"a{k}", 0, e) for k, e in enumerate((0.004, 0.008, 0.016, 0.032, 0.064))]
        self.assertEqual([len(b) for b in group_brackets(frames, frames_per_bracket=3)[0]], [5])


if __name__ == "__main__":
    unittest.main()
