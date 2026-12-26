import json
import sqlite3
from datetime import date, timedelta

import pandas as pd
import pytest

from spotify_forecast.evaluation import (
    calculate_metric_values,
    freeze_evaluation_plan,
    run_development_benchmark,
)
from spotify_forecast.profiling import profile_dataset


def _fixture_profile(tmp_path, *, duplicate_key=False, market_gap=False):
    source = tmp_path / "charts.csv"
    first = date(2024, 1, 1)
    rows = []
    first_target = (first + timedelta(days=7)).isoformat()
    missing_label_date = (first + timedelta(days=8)).isoformat()
    missing_market_date = (first + timedelta(days=10)).isoformat()
    for offset in range(125):
        day = (first + timedelta(days=offset)).isoformat()
        if market_gap and day == missing_market_date:
            rows.append(("other-market-track", "zz", day, str(500 + offset)))
            continue
        rows.append(("track-a", "US", day, str(100 + offset)))
        if day != missing_label_date:
            rows.append(("track-b", "US", day, str(200 + offset)))
        if day == first_target:
            rows.append(("future-only", "US", day, "999"))
    if duplicate_key:
        rows.append(("track-a", "US", first.isoformat(), "100"))
    pd.DataFrame(
        rows, columns=["uri", "country", "date", "streams"]
    ).to_csv(source, index=False)
    profile = profile_dataset(
        source, tmp_path / "profile", chunk_rows=17, cache_kib=256
    )
    return profile, tmp_path / "profile" / profile["profile_file"], first_target


def test_frozen_plan_uses_structural_scope_and_reserves_holdout(tmp_path):
    profile, profile_path, _ = _fixture_profile(tmp_path)

    plan, manifest = freeze_evaluation_plan(profile_path, tmp_path / "frozen")

    assert plan["market_scope"] == ["US"]
    assert [item["name"] for item in plan["development_periods"]] == [
        "development_1",
        "development_2",
    ]
    assert sum(
        len(item["target_dates"]) for item in plan["development_periods"]
    ) == 90
    assert len(plan["final_holdout"]["target_dates"]) == 28
    assert plan["final_holdout"]["reserved_not_evaluated"] is True
    assert plan["development_periods"][0]["end"] < plan["development_periods"][1]["start"]
    assert plan["development_periods"][1]["end"] < plan["final_holdout"]["start"]
    assert manifest["holdout_evaluation"] == "not executed"
    assert manifest["history_dates_retained_before_development"]


def test_benchmark_aligns_calendar_lags_and_ignores_future_membership(tmp_path):
    _, profile_path, first_target = _fixture_profile(tmp_path)
    plan, _ = freeze_evaluation_plan(profile_path, tmp_path / "frozen")

    metrics = run_development_benchmark(
        profile_path, tmp_path / "frozen" / "evaluation-v1.json", tmp_path / "results"
    )
    predictions = pd.read_csv(
        tmp_path / "results" / metrics["prediction_file"], parse_dates=["target_date"]
    )
    first_day = predictions.loc[predictions["target_date"].eq(first_target)]

    assert "future-only" not in set(first_day["uri"])
    track_a = first_day.loc[first_day["uri"].eq("track-a")].iloc[0]
    assert track_a["seasonal_persistence_prediction"] == 100
    assert track_a["persistence_prediction"] == 106
    assert track_a["lag_7_available"]
    assert metrics["holdout_dates_evaluated"] == 0
    assert metrics["holdout_predictions_generated"] == 0
    assert set(predictions["target_date"].dt.strftime("%Y-%m-%d")).isdisjoint(
        plan["final_holdout"]["target_dates"]
    )


def test_missing_labels_are_coverage_not_zero_and_common_support_matches(tmp_path):
    _, profile_path, _ = _fixture_profile(tmp_path, market_gap=True)
    freeze_evaluation_plan(profile_path, tmp_path / "frozen")
    metrics = run_development_benchmark(
        profile_path, tmp_path / "frozen" / "evaluation-v1.json", tmp_path / "results"
    )
    predictions = pd.read_csv(
        tmp_path / "results" / metrics["prediction_file"], parse_dates=["target_date"]
    )
    missing = predictions.loc[
        predictions["uri"].eq("track-b") & ~predictions["label_available"]
    ]
    assert len(missing) == 2
    assert missing["target_streams"].isna().all()
    assert missing["target_market_date_observed"].sum() == 1
    assert (~missing["target_market_date_observed"]).sum() == 1

    market_coverage = next(
        row
        for row in metrics["coverage"]
        if row["period"] == "development_1" and row["market"] == "US"
    )
    assert market_coverage["observed_target_labels"] < market_coverage[
        "origin_generated_candidates"
    ]
    assert market_coverage["missing_labels_on_observed_market_dates"] == 2
    assert market_coverage["missing_labels_on_absent_market_dates"] == 2
    assert market_coverage["target_market_date_absent_candidates"] == 2
    assert market_coverage["scored_persistence_common"] == market_coverage[
        "scored_seasonal_common"
    ]

    persistence = predictions.loc[
        predictions["label_available"] & predictions["persistence_prediction"].notna()
    ]
    reconstructed = calculate_metric_values(
        persistence["target_streams"], persistence["persistence_prediction"]
    )
    stored = next(
        row
        for row in metrics["metrics"]
        if row["period"] == "development_1"
        and row["market"] == "__POOLED__"
        and row["baseline"] == "persistence"
        and row["support"] == "all_labeled"
    )
    # Reconstruct a single window from the saved candidate-level predictions.
    development_1_dates = {
        day
        for period in json.loads(
            (tmp_path / "frozen" / "evaluation-v1.json").read_text()
        )["development_periods"]
        if period["name"] == "development_1"
        for day in period["target_dates"]
    }
    window_rows = predictions.loc[
        predictions["target_date"].dt.strftime("%Y-%m-%d").isin(
            development_1_dates
        )
        & predictions["label_available"]
    ]
    reconstructed_window = calculate_metric_values(
        window_rows["target_streams"], window_rows["persistence_prediction"]
    )
    assert reconstructed_window["scored_observations"] == stored["scored_observations"]
    assert reconstructed_window["mae"] == stored["mae"]
    assert reconstructed_window["rmse"] == stored["rmse"]
    assert reconstructed_window["wape"] == stored["wape"]
    assert reconstructed["scored_observations"] > stored["scored_observations"]


def test_profiled_key_count_agrees_with_foundation_observation_validation(tmp_path):
    profile, profile_path, _ = _fixture_profile(tmp_path)
    database = profile_path.parent / profile["scan"]["sqlite_database"]
    with sqlite3.connect(database) as connection:
        unique_keys = connection.execute(
            "SELECT count(*) FROM observation_keys"
        ).fetchone()[0]
        invalid_rows = connection.execute(
            "SELECT coalesce(sum(key_rows - valid_stream_rows), 0) "
            "FROM observation_keys"
        ).fetchone()[0]
    assert unique_keys == profile["scan"]["rows_scanned"]
    assert invalid_rows == 0


def test_duplicate_profile_can_freeze_scope_but_cannot_run_benchmark(tmp_path):
    profile, profile_path, _ = _fixture_profile(tmp_path, duplicate_key=True)

    plan, _ = freeze_evaluation_plan(profile_path, tmp_path / "frozen")

    assert profile["duplicates"]["duplicate_extra_rows"] == 1
    assert plan["benchmark_eligibility"]["eligible"] is False
    with pytest.raises(ValueError, match="benchmark blocked"):
        run_development_benchmark(
            profile_path,
            tmp_path / "frozen" / "evaluation-v1.json",
            tmp_path / "results",
        )
    assert not list((tmp_path / "results").glob("development-predictions-*.csv.gz"))
