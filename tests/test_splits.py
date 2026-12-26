import unittest

import pandas as pd

from spotify_forecast import split_complete_dates


class CompleteDateSplitTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            [
                ("a", "2024-01-01"),
                ("b", "2024-01-01"),
                ("a", "2024-01-02"),
                ("a", "2024-01-03"),
                ("b", "2024-01-03"),
                ("a", "2024-01-04"),
                ("a", "2024-01-05"),
                ("b", "2024-01-05"),
                ("a", "2024-01-06"),
                ("a", "2024-01-07"),
            ],
            columns=["uri", "target_date"],
        )

    def test_repeated_observations_on_date_stay_in_same_partition(self):
        split = split_complete_dates(
            self.data,
            development_periods=[("2024-01-01", "2024-01-02"), ("2024-01-03", "2024-01-04")],
            final_holdout_period=("2024-01-05", "2024-01-06"),
        )
        self.assertEqual(len(split.development), 2)
        for partition in (*split.development, split.final_holdout, split.excluded):
            counts = partition.groupby("target_date")["uri"].nunique()
            self.assertTrue(counts.index.is_unique)
        self.assertEqual(
            split.development[0].loc[
                split.development[0]["target_date"].eq("2024-01-01")
            ]["uri"].tolist(),
            ["a", "b"],
        )
        self.assertEqual(
            split.final_holdout.loc[
                split.final_holdout["target_date"].eq("2024-01-05")
            ]["uri"].tolist(),
            ["a", "b"],
        )

    def test_split_boundaries_are_strictly_ordered_and_non_overlapping(self):
        split = split_complete_dates(
            self.data,
            development_periods=[("2024-01-01", "2024-01-02"), ("2024-01-03", "2024-01-04")],
            final_holdout_period=("2024-01-05", "2024-01-06"),
        )
        self.assertLess(
            split.development[0]["target_date"].max(),
            split.development[1]["target_date"].min(),
        )
        self.assertLess(
            split.development[1]["target_date"].max(),
            split.final_holdout["target_date"].min(),
        )

    def test_overlapping_or_touching_periods_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "strictly ordered"):
            split_complete_dates(
                self.data,
                development_periods=[("2024-01-01", "2024-01-03"), ("2024-01-03", "2024-01-04")],
                final_holdout_period=("2024-01-05", "2024-01-06"),
            )
        with self.assertRaisesRegex(ValueError, "final holdout"):
            split_complete_dates(
                self.data,
                development_periods=[("2024-01-01", "2024-01-05")],
                final_holdout_period=("2024-01-05", "2024-01-06"),
            )

    def test_unparseable_split_date_is_rejected(self):
        invalid = self.data.copy()
        invalid.loc[0, "target_date"] = "not-a-date"
        with self.assertRaisesRegex(ValueError, "calendar dates"):
            split_complete_dates(
                invalid,
                development_periods=[("2024-01-01", "2024-01-02")],
                final_holdout_period=("2024-01-05", "2024-01-06"),
            )


if __name__ == "__main__":
    unittest.main()
