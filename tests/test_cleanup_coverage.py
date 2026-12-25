"""Cache eviction requires real vision coverage, not one late timestamp."""
import unittest

from collectkb.media import covered_seconds


class CoverageTests(unittest.TestCase):
    def test_disjoint_spans_add_up(self):
        self.assertAlmostEqual(covered_seconds([(0, 10), (20, 30), (40, 50)]), 30.0)

    def test_overlapping_spans_are_not_counted_twice(self):
        self.assertAlmostEqual(covered_seconds([(0, 20), (10, 30), (25, 40)]), 40.0)

    def test_one_late_frame_does_not_cover_a_long_video(self):
        self.assertLess(covered_seconds([(900, 905)]), 1200 * 0.5)

    def test_none_end_falls_back_to_start(self):
        # A frame without an end still has a start; it covers no duration of its own.
        self.assertAlmostEqual(covered_seconds([(5, None), (30, 40)]), 10.0)

    def test_empty_spans_cover_nothing(self):
        self.assertEqual(covered_seconds([]), 0.0)


if __name__ == '__main__':
    unittest.main()
