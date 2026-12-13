import unittest

import numpy as np
from sklearn.model_selection import train_test_split

from evaluate import SEED, rules
from make_data import make_rows


class TestBasics(unittest.TestCase):
    def test_data_is_repeatable(self):
        self.assertEqual(make_rows(), make_rows())

    def test_only_known_labels(self):
        labels = {row[-1] for row in make_rows()}
        self.assertEqual(labels, {"P1", "P2", "P3"})

    def test_rules_give_expected_labels(self):
        # columns: tier, error rate, alerts in group, customer facing, off hours, runbook
        x = np.array([[1, 10, 1, 1, 0, 0],
                      [1, 10, 1, 0, 0, 0],
                      [3, 80, 1, 0, 0, 0],
                      [3, 10, 1, 0, 0, 0]])
        self.assertEqual(list(rules(x)), ["P1", "P2", "P2", "P3"])

    def test_train_and_test_do_not_overlap(self):
        ids = np.arange(1000)
        train, test = train_test_split(ids, test_size=0.2, random_state=SEED)
        self.assertEqual(len(set(train) & set(test)), 0)
        self.assertEqual(len(train) + len(test), 1000)


if __name__ == "__main__":
    unittest.main()