import unittest

import numpy as np
import pandas as pd

from data import DAY, FEATURES, compute_features, dataset, split
from experiment import monitor, paired_daily_ci, queue, score_psi


class RiskExperimentTests(unittest.TestCase):
    def test_velocity_uses_only_strictly_earlier_rows(self):
        raw = pd.DataFrame({
            "txn_id": [0, 1, 2, 3], "day": [0, 1, 1, 1], "account": [1, 1, 1, 2],
            "time_s": [1, DAY + 1, DAY + 8, DAY + 9], "amount": [10, 20, 100, 50],
            "remote": [0, 0, 0, 0], "merchant_age_days": [10] * 4,
            "international": [0] * 4, "label": [0] * 4, "label_day": [4] * 4,
        })
        result = compute_features(raw)
        self.assertEqual(result.recent_count.tolist(), [0, 1, 1, 0])
        self.assertEqual(result.recent_amount.tolist(), [0, 10, 20, 0])
        self.assertAlmostEqual(result.amount_to_history.iloc[2], 100 / 15)
        raw.loc[2:, "amount"] *= 10
        pd.testing.assert_frame_equal(result[FEATURES].iloc[:2], compute_features(raw)[FEATURES].iloc[:2])

    def test_model_input_schema_excludes_label_columns(self):
        self.assertFalse({"label", "label_day", "prior_mean"} & set(FEATURES))

    def test_split_respects_delayed_label_cutoffs(self):
        train, tune, test = split(compute_features(dataset(per_day=20)))
        self.assertLess(train.label_day.max(), tune.day.min())
        self.assertLess(tune.label_day.max(), test.day.min())
        self.assertEqual(test.day.min(), 85)

    def test_review_budget_and_tie_break(self):
        frame = pd.DataFrame({"txn_id": list(range(39, -1, -1)), "day": [1] * 20 + [2] * 20,
                              "label": [0] * 40, "label_day": [4] * 40})
        ranked = queue(frame, np.ones(40))
        self.assertEqual(ranked[ranked.review].txn_id.tolist(), [20, 0])

    def test_paired_bootstrap_has_zero_delta_for_same_predictions(self):
        frame = pd.DataFrame({"txn_id": range(40), "day": [1] * 20 + [2] * 20,
                              "label": [1, 1] + [0] * 38, "label_day": [4] * 40})
        result = queue(frame, np.arange(40))
        self.assertEqual(paired_daily_ci(result, result), [0.0, 0.0])

    def test_monitor_filters_labels_not_yet_matured(self):
        frame = pd.DataFrame({"day": [1, 2, 2], "label": [1, 0, 1], "label_day": [3, 8, 9],
                              "score": [.1, .2, .3], "review": [True, True, False]})
        result = monitor(frame, np.linspace(0, 1, 100), 5)
        self.assertEqual((result["matured"], result["matured_reviews"]), (1, 1))
        self.assertEqual(result["matured_review_precision"], 1.0)

    def test_psi_detects_designed_shift(self):
        reference = np.linspace(0, 1, 100)
        self.assertAlmostEqual(score_psi(reference, reference), 0.0)
        self.assertGreater(score_psi(reference, reference + .6), .2)


if __name__ == "__main__":
    unittest.main()
