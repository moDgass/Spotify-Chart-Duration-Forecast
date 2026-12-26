import json
import sqlite3

import pandas as pd

from spotify_forecast.data import validate_observations
from spotify_forecast.profiling import profile_dataset


def _write_csv(path, rows):
    pd.DataFrame(rows, columns=["uri", "country", "date", "streams"]).to_csv(
        path, index=False
    )


def test_duplicate_keys_across_chunks_and_conflicts_are_counted(tmp_path):
    source = tmp_path / "charts.csv"
    _write_csv(
        source,
        [
            ("track-a", "US", "2025-01-01", "10"),
            ("track-b", "US", "2025-01-01", "20"),
            ("track-a", "US", "2025-01-01", "11"),
        ],
    )

    profile = profile_dataset(source, tmp_path / "out", chunk_rows=1)

    assert profile["scan"]["rows_scanned"] == 3
    assert profile["duplicates"]["duplicate_key_groups"] == 1
    assert profile["duplicates"]["duplicate_extra_rows"] == 1
    assert profile["duplicates"]["groups_with_conflicting_valid_streams"] == 1
    assert profile["benchmark_blockers"]["duplicate_extra_rows"] == 1


def test_invalid_records_are_counted_and_block_benchmark(tmp_path):
    source = tmp_path / "charts.csv"
    _write_csv(
        source,
        [
            ("track-a", "US", "2025-01-01", "10"),
            ("", "US", "2025-01-02", "20"),
            ("track-b", "US", "bad-date", "30"),
            ("track-c", "US", "2025-01-03", "-1"),
            ("track-d", "US", "2025-01-04", "not-a-number"),
        ],
    )

    profile = profile_dataset(source, tmp_path / "out", chunk_rows=2)

    assert profile["scan"]["rows_scanned"] == 5
    assert profile["scan"]["invalid_uri_rows"] == 1
    assert profile["scan"]["invalid_date_rows"] == 1
    assert profile["scan"]["invalid_stream_rows"] == 2
    assert profile["scan"]["invalid_records"] == 4
    assert profile["benchmark_blockers"]["invalid_records"] == 4


def test_streaming_profile_matches_in_memory_reference(tmp_path):
    source = tmp_path / "charts.csv"
    rows = [
        ("track-a", "US", "2025-01-01", "10"),
        ("track-b", "US", "2025-01-01", "20"),
        ("track-a", "GB", "2025-01-01", "30"),
        ("track-a", "US", "2025-01-02", "11"),
        ("track-a", "GB", "2025-01-02", "31"),
    ]
    _write_csv(source, rows)

    profile = profile_dataset(source, tmp_path / "out", chunk_rows=2)

    expected = validate_observations(
        pd.DataFrame(rows, columns=["uri", "country", "date", "streams"])
    )
    expected_counts = (
        expected.groupby(["country", "date"])
        .size()
        .sort_index()
        .to_dict()
    )
    database = tmp_path / "out" / profile["scan"]["sqlite_database"]
    with sqlite3.connect(database) as connection:
        actual_counts = {
            (country, pd.Timestamp(day)): count
            for country, day, count in connection.execute(
                "SELECT country, date, row_count FROM market_day"
            )
        }
        key_count = connection.execute(
            "SELECT count(*) FROM observation_keys"
        ).fetchone()[0]

    assert actual_counts == expected_counts
    assert key_count == len(expected)
    assert profile["scan"]["rows_scanned"] == len(expected)
    assert json.loads(
        (tmp_path / "out" / profile["profile_file"]).read_text()
    )["source"]["sha256"] == profile["source"]["sha256"]


def test_smoke_is_explicitly_partial_and_only_scans_limit(tmp_path):
    source = tmp_path / "charts.csv"
    _write_csv(
        source,
        [(f"track-{i}", "US", "2025-01-01", str(i)) for i in range(10)],
    )

    profile = profile_dataset(
        source, tmp_path / "out", mode="smoke", max_rows=3, chunk_rows=2
    )

    assert profile["mode"] == "smoke"
    assert profile["scan"]["rows_scanned"] == 3
    assert profile["complete_scan"] is False
