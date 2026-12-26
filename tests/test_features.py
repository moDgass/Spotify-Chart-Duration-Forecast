import unittest

import pandas as pd

from spotify_forecast import (
    attach_evaluation_labels,
    build_forecast_features,
    forecast_requests_from_origin_chart,
    validate_forecast_requests,
    validate_observations,
)


class ForecastFeatureTests(unittest.TestCase):
    def setUp(self):
        self.observations = pd.DataFrame(
            [
                ("track-a", "us", "2024-01-08", 18),
                ("track-a", "gb", "2024-01-02", 22),
                ("track-a", "us", "2024-01-02", 12),
                ("track-a", "gb", "2024-01-08", 28),
                ("track-a", "us", "2024-01-09", 99),
                ("track-a", "gb", "2024-01-09", 199),
                ("track-a", "us", "2024-01-10", 100),
            ],
            columns=["uri", "country", "date", "streams"],
        )
        self.origin_chart = self.observations.loc[
            self.observations["date"].eq("2024-01-08"),
            ["uri", "country", "date", "streams"],
        ]
        self.requests = forecast_requests_from_origin_chart(self.origin_chart)

    def test_unsorted_input_uses_exact_calendar_lags(self):
        features = build_forecast_features(self.observations, self.requests)
        us = features.loc[features["country"].eq("us")].iloc[0]
        self.assertEqual(us["streams_lag_1_calendar_day"], 18)
        self.assertEqual(us["streams_lag_7_calendar_days"], 12)
        self.assertEqual(us["history_coverage"], 1.0)

    def test_lags_are_matched_within_market(self):
        features = build_forecast_features(self.observations, self.requests)
        gb = features.loc[features["country"].eq("gb")].iloc[0]
        self.assertEqual(gb["streams_lag_1_calendar_day"], 28)
        self.assertEqual(gb["streams_lag_7_calendar_days"], 22)

    def test_calendar_gap_is_missing_not_previous_observation(self):
        history = self.observations.loc[
            self.observations["country"].eq("us")
            & self.observations["date"].isin(["2024-01-08", "2024-01-10"])
        ]
        request = pd.DataFrame(
            [("track-a", "us", "2024-01-08")],
            columns=["uri", "country", "origin_date"],
        )
        feature = build_forecast_features(history, request).iloc[0]
        self.assertEqual(feature["streams_lag_1_calendar_day"], 18)
        self.assertTrue(pd.isna(feature["streams_lag_7_calendar_days"]))
        self.assertFalse(feature["lag_7_available"])
        self.assertEqual(feature["history_coverage"], 0.5)

    def test_forecast_does_not_require_target_row(self):
        history = self.observations.loc[self.observations["date"].lt("2024-01-09")]
        features = build_forecast_features(history, self.requests)
        self.assertEqual(len(features), 2)
        self.assertEqual(set(features["target_date"]), {pd.Timestamp("2024-01-09")})

    def test_missing_history_is_explicit(self):
        request = pd.DataFrame(
            [("new-track", "us", "2024-01-08")],
            columns=["uri", "country", "origin_date"],
        )
        feature = build_forecast_features(self.observations, request).iloc[0]
        self.assertTrue(pd.isna(feature["streams_lag_1_calendar_day"]))
        self.assertTrue(pd.isna(feature["streams_lag_7_calendar_days"]))
        self.assertFalse(feature["lag_1_available"])
        self.assertFalse(feature["lag_7_available"])
        self.assertEqual(feature["history_coverage"], 0.0)

    def test_target_day_stream_mutation_does_not_change_features(self):
        original = build_forecast_features(self.observations, self.requests)
        changed = self.observations.copy()
        changed.loc[changed["date"].eq("2024-01-09"), "streams"] = 999_999
        mutated = build_forecast_features(changed, self.requests)
        pd.testing.assert_frame_equal(original, mutated)

    def test_future_observation_mutation_does_not_change_earlier_features(self):
        original = build_forecast_features(self.observations, self.requests)
        changed = self.observations.copy()
        changed.loc[changed["date"].eq("2024-01-10"), "streams"] = 999_999
        mutated = build_forecast_features(changed, self.requests)
        pd.testing.assert_frame_equal(original, mutated)

    def test_inference_features_and_evaluation_labels_are_separate(self):
        training_requests = forecast_requests_from_origin_chart(self.origin_chart)
        inference_requests = pd.DataFrame(
            [
                ("track-a", country, "2024-01-08")
                for country in ("us", "gb")
            ],
            columns=["uri", "country", "origin_date"],
        )
        training_features = build_forecast_features(
            self.observations,
            training_requests,
        )
        inference_features = build_forecast_features(
            self.observations,
            validate_forecast_requests(inference_requests),
        )
        pd.testing.assert_frame_equal(training_features, inference_features)

        labels = attach_evaluation_labels(training_features, self.observations)
        self.assertIn("target_streams", labels.columns)
        self.assertNotIn("target_streams", training_features.columns)
        self.assertEqual(set(labels["target_streams"]), {99.0, 199.0})
        self.assertTrue(labels["label_available"].all())

    def test_unavailable_evaluation_label_is_not_zero(self):
        features = build_forecast_features(self.observations, self.requests)
        without_target = self.observations.loc[
            self.observations["date"].ne("2024-01-09")
        ]
        labels = attach_evaluation_labels(features, without_target)
        self.assertFalse(labels["label_available"].any())
        self.assertTrue(labels["target_streams"].isna().all())

    def test_duplicate_observation_keys_are_rejected(self):
        duplicate = pd.concat(
            [self.observations, self.observations.iloc[[0]]], ignore_index=True
        )
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_observations(duplicate)

    def test_malformed_observations_are_rejected(self):
        invalid_rows = [
            ("", "us", "2024-01-08", 1),
            ("track-a", " ", "2024-01-08", 1),
            ("track-a", "us", "not-a-date", 1),
            ("track-a", "us", "2024-01-08", -1),
            ("track-a", "us", "2024-01-08", float("inf")),
            ("track-a", "us", "2024-01-08", float("nan")),
        ]
        for row in invalid_rows:
            with self.subTest(row=row):
                with self.assertRaises(ValueError):
                    validate_observations(
                        pd.DataFrame([row], columns=self.observations.columns)
                    )

    def test_missing_required_observation_column_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            validate_observations(self.observations.drop(columns="streams"))

    def test_numeric_date_is_rejected(self):
        invalid = self.observations.iloc[[0]].copy()
        invalid["date"] = 20240108
        with self.assertRaisesRegex(ValueError, "calendar dates"):
            validate_observations(invalid)

    def test_duplicate_forecast_requests_are_rejected(self):
        duplicate = pd.concat([self.requests, self.requests.iloc[[0]]])
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_forecast_requests(duplicate)

    def test_origin_chart_must_be_one_date(self):
        with self.assertRaisesRegex(ValueError, "exactly one date"):
            forecast_requests_from_origin_chart(self.observations)


if __name__ == "__main__":
    unittest.main()
