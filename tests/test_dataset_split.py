import unittest

from data_gen.dataset_split import split_item_names


class DatasetSplitTest(unittest.TestCase):
    def test_disjoint_and_whole_fields(self):
        train = [
            'Chinese#ZH-Alto-10#Mixed_Voice_and_Falsetto#song#Control_Group#0',
            'Chinese#ZH-Alto-2#Breathy#my-test#Control_Group#0',
            'English#EN-Bass-1#Chinese#ZH-Alto-1#Control_Group#0',
        ]
        valid = ['Chinese#ZH-Alto-2#Breathy#test#Control_Group#0']
        test = ['Chinese#ZH-Alto-1#Mixed_Voice_and_Falsetto#song#Control_Group#0']
        names = [train[0], valid[0], test[0], *train[1:]]
        self.assertEqual(
            split_item_names(names, ['Chinese#ZH-Alto-1'], ['Chinese#ZH-Alto-2#Breathy#test']),
            (train, test, valid),
        )

    def test_empty_selectors(self):
        names = ['a#singer#song#0', 'a#singer#other#0']
        self.assertEqual(split_item_names(names, [], []), (names, [], []))

    def test_identical_explicit_selectors(self):
        names = ['a#singer1#song#0', 'a#singer2#song#0']
        with self.assertRaises(ValueError):
            split_item_names(names, ['a#singer1'], ['a#singer1'])

    def test_complete_id_and_trailing_separator(self):
        names = ['a#singer1#song#0', 'a#singer1#song#01', 'a#singer2#song#0']
        self.assertEqual(
            split_item_names(names, [names[0]], ['a#singer2#']),
            ([names[1]], [names[0]], [names[2]]),
        )

    def test_distinct_overlapping_selectors(self):
        names = ['a#singer1#song#0']
        with self.assertRaises(ValueError):
            split_item_names(names, ['a#singer1'], ['a#singer1#song'])

    def test_unmatched_selectors(self):
        with self.assertRaises(ValueError):
            split_item_names(['a#singer10#song#0'], ['a#singer1'], [])

    def test_invalid_selectors(self):
        for invalid in ('singer', [''], ['#'], [False]):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    split_item_names(['a#singer#song#0'], invalid, [])
