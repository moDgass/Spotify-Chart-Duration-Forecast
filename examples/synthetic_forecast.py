"""Run a small synthetic next-calendar-day streams forecast example."""

import pandas as pd

from spotify_forecast import (
    attach_evaluation_labels,
    build_forecast_features,
    forecast_requests_from_origin_chart,
)

observations = pd.DataFrame(
    [
        ("track-demo", "us", "2025-01-01", 100),
        ("track-demo", "us", "2025-01-02", 120),
        ("track-demo", "us", "2025-01-08", 150),
        ("track-demo", "us", "2025-01-09", 160),
    ],
    columns=["uri", "country", "date", "streams"],
)

origin_chart = observations.loc[observations["date"].eq("2025-01-08")]
requests = forecast_requests_from_origin_chart(origin_chart)
features = build_forecast_features(observations, requests)
evaluation_labels = attach_evaluation_labels(features, observations)

print("Forecast features (target-day label excluded):")
print(features.to_string(index=False))
print("\nEvaluation labels (separate from features):")
print(evaluation_labels.to_string(index=False))
