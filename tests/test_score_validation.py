import unittest

import numpy as np

from data_gen.score_validation import align_f0, aligned_frame_count, validate_score
from data_gen.dataset_split import split_item_names


class RegressionTest(unittest.TestCase):
    def test_unmatched_partial_selector(self):
        with self.assertRaises(ValueError):
            split_item_names(['a#0', 'b#0'], ['a', 'missing'], ['b'])

    def test_alignment_frame_crop(self):
        self.assertEqual(aligned_frame_count([1, 1, 2, 2, 3, 3], [0]*6, 6, 3, 6, 2, 2), 4)

    def test_alignment_full(self):
        self.assertEqual(aligned_frame_count([1, 1, 2, 2, 0, 0], [0]*6, 6, 2, 6, 2, 2), 4)

    def test_alignment_invalid(self):
        for alignment, pitch in [([1, 3], [0, 0]), ([1, -1], [0, 0]), ([1, 0, 2], [0, 0, 0]),
                                 ([1, 2], [0]), ([1, 2], [0, np.nan]), ([0, 0], [0, 0])]:
            with self.subTest(alignment=alignment, pitch=pitch), self.assertRaises(ValueError):
                aligned_frame_count(alignment, pitch, len(alignment), 2, len(alignment), 1, 2)

    def test_f0_negative_padding(self):
        np.testing.assert_array_equal(align_f0(np.arange(8), 10, 4), [0]*4 + list(range(6)))
        np.testing.assert_array_equal(align_f0(np.arange(3), 8, 4), [0]*4 + list(range(3)) + [0])

    def test_f0_invalid(self):
        for f0, n in [([np.nan], 4), ([-1], 4), ([0]*20, 4), ([0], 0)]:
            with self.subTest(f0=f0, n=n), self.assertRaises(ValueError):
                align_f0(f0, n, 4)

    def test_score(self):
        validate_score([1, 2], [0, 60], [0.1, 0.2], [1, 2])
        for notes, durations, types in [([1], [0.1, 0.2], [1, 2]), ([100, 1], [0.1, 0.2], [1, 2]),
                                        ([0, 1], [-1, 0.2], [1, 2]), ([0, 1], [0.1, 0.2], [5, 2])]:
            with self.subTest(notes=notes, durations=durations, types=types), self.assertRaises(ValueError):
                validate_score([1, 2], notes, durations, types)


if __name__ == '__main__':
    unittest.main()
