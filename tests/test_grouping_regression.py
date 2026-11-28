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

    def test_known_weakness_brackets_ten_seconds_apart_merge_silently(self):
        """Documents CURRENT behaviour, not desired behaviour: two separate 3-shot
        brackets shot <= 10 s apart become one 6-frame bracket with no warning."""
        frames = [frame(n, 0) for n in ("a1", "a2", "a3")] + [frame(n, 10) for n in ("b1", "b2", "b3")]
        brackets, warnings = group_brackets(frames)
        self.assertEqual(names(brackets), [["a1", "a2", "a3", "b1", "b2", "b3"]])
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
        self.assertEqual(warnings, ["some files have no EXIF timestamp; grouping by filename order",
                                    "incomplete bracket skipped (1 of 3): g"])


if __name__ == "__main__":
    unittest.main()
