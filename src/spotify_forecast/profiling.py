"""Disk-backed, chunked profiling for the local daily chart CSV."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sqlite3
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .data import OBSERVATION_COLUMNS

PROFILE_SCHEMA_VERSION = 1
DEFAULT_CHUNK_ROWS = 2_000
COMMIT_EVERY_CHUNKS = 25
SQLITE_CACHE_KIB = 8 * 1024
KEY_COLUMNS = ("uri", "country", "date")
UPSERT_KEYS = """
INSERT INTO observation_keys
    (uri, country, date, key_rows, valid_stream_rows, min_streams, max_streams)
VALUES (?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(uri, country, date) DO UPDATE SET
    key_rows = observation_keys.key_rows + excluded.key_rows,
    valid_stream_rows = observation_keys.valid_stream_rows + excluded.valid_stream_rows,
    min_streams = CASE
        WHEN excluded.min_streams IS NULL THEN observation_keys.min_streams
        WHEN observation_keys.min_streams IS NULL THEN excluded.min_streams
        ELSE min(observation_keys.min_streams, excluded.min_streams)
    END,
    max_streams = CASE
        WHEN excluded.max_streams IS NULL THEN observation_keys.max_streams
        WHEN observation_keys.max_streams IS NULL THEN excluded.max_streams
        ELSE max(observation_keys.max_streams, excluded.max_streams)
    END
"""


def _create_profile_db(database_path: Path, cache_kib: int = SQLITE_CACHE_KIB) -> sqlite3.Connection:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path)
    connection.execute(f"PRAGMA cache_size = -{cache_kib}")
    connection.execute("PRAGMA temp_store = FILE")
    connection.execute("PRAGMA journal_mode = DELETE")
    connection.executescript(
        """
        CREATE TABLE observation_keys (
            uri TEXT NOT NULL,
            country TEXT NOT NULL,
            date TEXT NOT NULL,
            key_rows INTEGER NOT NULL,
            valid_stream_rows INTEGER NOT NULL,
            min_streams REAL,
            max_streams REAL,
            PRIMARY KEY (uri, country, date)
        ) WITHOUT ROWID;
        CREATE TABLE market_day (
            country TEXT NOT NULL,
            date TEXT NOT NULL,
            row_count INTEGER NOT NULL,
            valid_stream_rows INTEGER NOT NULL,
            PRIMARY KEY (country, date)
        ) WITHOUT ROWID;
        """
    )
    return connection


def _table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}


def ingest_profile_chunk(
    connection: sqlite3.Connection, chunk: pd.DataFrame
) -> dict[str, int]:
    """Validate/aggregate one pandas chunk and UPSERT keys across chunk edges."""
    missing_columns = set(OBSERVATION_COLUMNS).difference(chunk.columns)
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {sorted(missing_columns)}")

    frame = chunk.loc[:, OBSERVATION_COLUMNS].copy()
    uri = frame["uri"].astype("string").str.strip()
    country = frame["country"].astype("string").str.strip()
    key_valid = (
        uri.notna()
        & uri.ne("")
        & country.notna()
        & country.ne("")
    )

    raw_dates = frame["date"].astype("string").str.strip()
    dates = pd.Series(pd.NA, index=frame.index, dtype="string")
    try:
        parsed_dates = pd.to_datetime(raw_dates, errors="coerce", format="mixed")
        if pd.api.types.is_datetime64_any_dtype(parsed_dates.dtype):
            date_valid = parsed_dates.notna()
            if isinstance(parsed_dates.dtype, pd.DatetimeTZDtype):
                date_valid &= False
            else:
                date_valid &= parsed_dates.eq(parsed_dates.dt.normalize())
                dates.loc[date_valid] = parsed_dates.loc[date_valid].dt.strftime(
                    "%Y-%m-%d"
                )
        else:
            date_valid = pd.Series(False, index=frame.index)
    except (TypeError, ValueError, OverflowError):
        date_valid = pd.Series(False, index=frame.index)
    date_valid &= raw_dates.ne("")

    streams = pd.to_numeric(frame["streams"].astype("string").str.strip(), errors="coerce")
    finite_streams = streams.map(
        lambda value: pd.notna(value) and float("-inf") < float(value) < float("inf")
    )
    stream_valid = streams.notna() & finite_streams & streams.ge(0)
    valid_key = key_valid & date_valid

    counts = {
        "rows_scanned": int(len(frame)),
        "invalid_uri_rows": int((uri.isna() | uri.eq("")).sum()),
        "invalid_country_rows": int((country.isna() | country.eq("")).sum()),
        "invalid_date_rows": int((~date_valid).sum()),
        "invalid_stream_rows": int((~stream_valid).sum()),
        "invalid_records": int((~(key_valid & date_valid & stream_valid)).sum()),
        "valid_key_date_rows": int(valid_key.sum()),
    }

    valid = pd.DataFrame(
        {
            "uri": uri[valid_key],
            "country": country[valid_key],
            "date": dates[valid_key],
            "streams": streams[valid_key],
            "stream_valid": stream_valid[valid_key],
        }
    )
    if valid.empty:
        return counts

    valid["valid_streams"] = valid["streams"].where(valid["stream_valid"])
    group = valid.groupby(list(KEY_COLUMNS), sort=False, dropna=False)
    sizes = group.size().rename("key_rows")
    stream_stats = group["valid_streams"].agg(
        valid_stream_rows="count", min_streams="min", max_streams="max"
    )
    aggregated = sizes.to_frame().join(stream_stats).reset_index()
    rows = [
        (
            str(row.uri),
            str(row.country),
            str(row.date),
            int(row.key_rows),
            int(row.valid_stream_rows),
            None if pd.isna(row.min_streams) else float(row.min_streams),
            None if pd.isna(row.max_streams) else float(row.max_streams),
        )
        for row in aggregated.itertuples(index=False)
    ]
    connection.executemany(UPSERT_KEYS, rows)

    market_counts = (
        valid.groupby(["country", "date"], sort=False)
        .agg(row_count=("uri", "size"), valid_stream_rows=("stream_valid", "sum"))
        .reset_index()
    )
    connection.executemany(
        """
        INSERT INTO market_day (country, date, row_count, valid_stream_rows)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(country, date) DO UPDATE SET
            row_count = market_day.row_count + excluded.row_count,
            valid_stream_rows = market_day.valid_stream_rows + excluded.valid_stream_rows
        """,
        [
            (str(row.country), str(row.date), int(row.row_count), int(row.valid_stream_rows))
            for row in market_counts.itertuples(index=False)
        ],
    )
    return counts


def _sha256_file(path: Path, progress_bytes: int = 256 * 1024 * 1024) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    last_progress = 0
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
            total += len(block)
            if total - last_progress >= progress_bytes:
                print(f"SHA-256 progress: {total:,} bytes")
                last_progress = total
    return digest.hexdigest(), total


def _history_summary(connection: sqlite3.Connection) -> dict[str, dict[str, int]]:
    """Count exact 1/7-day predecessor availability using one track at a time."""
    by_market: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "unique_observation_keys": 0,
            "lag_1_available": 0,
            "lag_7_available": 0,
        }
    )
    current_key: tuple[str, str] | None = None
    dates_for_track: set[int] = set()

    def flush_track(key: tuple[str, str] | None, ordinals: set[int]) -> None:
        if key is None:
            return
        country = key[1]
        counters = by_market[country]
        for ordinal in ordinals:
            counters["unique_observation_keys"] += 1
            counters["lag_1_available"] += int(ordinal - 1 in ordinals)
            counters["lag_7_available"] += int(ordinal - 7 in ordinals)

    cursor = connection.execute(
        "SELECT uri, country, date FROM observation_keys ORDER BY uri, country, date"
    )
    while batch := cursor.fetchmany(20_000):
        for uri, country, date_text in batch:
            key = (uri, country)
            if current_key is not None and key != current_key:
                flush_track(current_key, dates_for_track)
                dates_for_track = set()
            current_key = key
            dates_for_track.add(datetime.strptime(date_text, "%Y-%m-%d").date().toordinal())
    flush_track(current_key, dates_for_track)
    return dict(by_market)


def _write_market_day_csv(connection: sqlite3.Connection, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    cursor = connection.execute(
        "SELECT country, date, row_count, valid_stream_rows "
        "FROM market_day ORDER BY date, country"
    )
    rows_written = 0
    with gzip.open(path, "wt", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["country", "date", "row_count", "valid_stream_rows"])
        while batch := cursor.fetchmany(20_000):
            writer.writerows(batch)
            rows_written += len(batch)
    return rows_written


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def profile_dataset(
    source_path: str | Path,
    output_dir: str | Path,
    *,
    mode: str = "full",
    max_rows: int = 10_000,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    cache_kib: int = SQLITE_CACHE_KIB,
) -> dict[str, Any]:
    """Hash and chunk-profile a CSV without retaining all source rows in RAM."""
    source = Path(source_path).resolve()
    destination = Path(output_dir).resolve()
    if mode not in {"full", "smoke"}:
        raise ValueError("mode must be 'full' or 'smoke'")
    if mode == "smoke" and max_rows <= 0:
        raise ValueError("max_rows must be positive in smoke mode")
    if chunk_rows <= 0 or cache_kib <= 0:
        raise ValueError("chunk_rows and cache_kib must be positive")
    if not source.is_file():
        raise FileNotFoundError(source)

    destination.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    initial_stat = source.stat()
    dataset_hash, hashed_bytes = _sha256_file(source)
    database_path = destination / f"profile-{dataset_hash[:16]}-{mode}.sqlite"
    if database_path.exists():
        raise FileExistsError(
            f"Profile database already exists: {database_path}; choose a new output directory"
        )

    connection = _create_profile_db(database_path, cache_kib=cache_kib)
    counters: dict[str, int] = defaultdict(int)
    parser_failure: dict[str, str] | None = None
    scan_started = time.monotonic()
    try:
        header = pd.read_csv(source, nrows=0, dtype="string", on_bad_lines="error")
        missing_columns = set(OBSERVATION_COLUMNS).difference(header.columns)
        if missing_columns:
            raise ValueError(f"CSV is missing required columns: {sorted(missing_columns)}")

        reader = pd.read_csv(
            source,
            dtype="string",
            keep_default_na=False,
            chunksize=chunk_rows,
            on_bad_lines="error",
            low_memory=False,
        )
        chunks_since_commit = 0
        for chunk in reader:
            if mode == "smoke":
                remaining = max_rows - counters["rows_scanned"]
                if remaining <= 0:
                    break
                chunk = chunk.iloc[:remaining]
            chunk_counts = ingest_profile_chunk(connection, chunk)
            for name, count in chunk_counts.items():
                counters[name] += count
            chunks_since_commit += 1
            if chunks_since_commit >= COMMIT_EVERY_CHUNKS:
                connection.commit()
                chunks_since_commit = 0
            if counters["rows_scanned"] and counters["rows_scanned"] % 500_000 < len(chunk):
                elapsed = time.monotonic() - scan_started
                print(f"Parsed {counters['rows_scanned']:,} rows in {elapsed:.1f}s")
            if mode == "smoke" and counters["rows_scanned"] >= max_rows:
                break
    except (pd.errors.ParserError, UnicodeError, OSError, ValueError) as error:
        parser_failure = {"type": type(error).__name__}
    finally:
        connection.commit()

    scan_seconds = time.monotonic() - scan_started
    print("Building the date/market lookup index in SQLite")
    connection.execute(
        "CREATE INDEX observation_keys_date_country "
        "ON observation_keys(date, country)"
    )
    connection.commit()
    final_stat = source.stat()
    source_unchanged = (
        initial_stat.st_size == final_stat.st_size
        and initial_stat.st_mtime_ns == final_stat.st_mtime_ns
        and hashed_bytes == initial_stat.st_size
    )

    duplicate_groups, duplicate_extra_rows, conflicting_groups = connection.execute(
        """
        SELECT
            coalesce(sum(CASE WHEN key_rows > 1 THEN 1 ELSE 0 END), 0),
            coalesce(sum(CASE WHEN key_rows > 1 THEN key_rows - 1 ELSE 0 END), 0),
            coalesce(sum(
                CASE WHEN key_rows > 1 AND min_streams IS NOT NULL
                           AND max_streams IS NOT NULL AND min_streams <> max_streams
                     THEN 1 ELSE 0 END
            ), 0)
        FROM observation_keys
        """
    ).fetchone()
    unique_keys = connection.execute("SELECT count(*) FROM observation_keys").fetchone()[0]
    market_day_count = connection.execute("SELECT count(*) FROM market_day").fetchone()[0]
    date_rows = connection.execute(
        "SELECT date, sum(row_count) FROM market_day GROUP BY date ORDER BY date"
    ).fetchall()
    market_rows = connection.execute(
        """
        SELECT country, sum(row_count), sum(valid_stream_rows), count(*),
               min(date), max(date)
        FROM market_day GROUP BY country ORDER BY country
        """
    ).fetchall()
    history = _history_summary(connection) if counters["rows_scanned"] else {}

    market_day_path = destination / f"market_by_date-{dataset_hash[:16]}-{mode}.csv.gz"
    exported_market_days = _write_market_day_csv(connection, market_day_path)
    connection.close()

    profile = {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "mode": mode,
        "complete_scan": mode == "full" and parser_failure is None and source_unchanged,
        "source": {
            "filename": source.name,
            "path": str(source),
            "size_bytes": initial_stat.st_size,
            "modified_time_utc": datetime.fromtimestamp(
                initial_stat.st_mtime, tz=timezone.utc
            ).isoformat(),
            "sha256": dataset_hash,
            "hash_bytes_read": hashed_bytes,
            "source_unchanged_during_scan": source_unchanged,
            "provenance": {
                "local_file": True,
                "known_candidate_source": "Kaggle dataset gonzalopezgil/spotify-charts-daily-updated",
                "source_version": "unknown; local file was not matched to a pinned download",
                "license": "unknown; no dataset-specific license evidence found locally",
            },
        },
        "scan": {
            "rows_scanned": counters["rows_scanned"],
            "valid_key_date_rows": counters["valid_key_date_rows"],
            "invalid_records": counters["invalid_records"],
            "invalid_uri_rows": counters["invalid_uri_rows"],
            "invalid_country_rows": counters["invalid_country_rows"],
            "invalid_date_rows": counters["invalid_date_rows"],
            "invalid_stream_rows": counters["invalid_stream_rows"],
            "parser_failure_events": int(parser_failure is not None),
            "parser_failure": parser_failure,
            "scan_seconds": round(scan_seconds, 3),
            "total_seconds": round(time.monotonic() - started, 3),
            "chunk_rows": chunk_rows,
            "commit_every_chunks": COMMIT_EVERY_CHUNKS,
            "sqlite_cache_kib": cache_kib,
            "sqlite_database": database_path.name,
            "market_day_summary_file": market_day_path.name,
            "market_day_rows_exported": exported_market_days,
        },
        "coverage": {
            "unique_observation_keys": unique_keys,
            "market_date_groups": market_day_count,
            "date_count_with_any_market_rows": len(date_rows),
            "first_date": date_rows[0][0] if date_rows else None,
            "last_date": date_rows[-1][0] if date_rows else None,
            "observed_dates": [row[0] for row in date_rows],
            "markets": [
                {
                    "country": row[0],
                    "valid_key_date_rows": int(row[1]),
                    "valid_stream_rows": int(row[2]),
                    "active_dates": int(row[3]),
                    "first_date": row[4],
                    "last_date": row[5],
                    "unique_observation_keys": history.get(row[0], {}).get(
                        "unique_observation_keys", 0
                    ),
                    "lag_1_available_keys": history.get(row[0], {}).get(
                        "lag_1_available", 0
                    ),
                    "lag_7_available_keys": history.get(row[0], {}).get(
                        "lag_7_available", 0
                    ),
                }
                for row in market_rows
            ],
        },
        "duplicates": {
            "duplicate_key_groups": int(duplicate_groups),
            "duplicate_extra_rows": int(duplicate_extra_rows),
            "groups_with_conflicting_valid_streams": int(conflicting_groups),
            "duplicates_cross_chunk_boundaries_checked": True,
        },
        "benchmark_blockers": {
            "invalid_records": int(counters["invalid_records"]),
            "duplicate_extra_rows": int(duplicate_extra_rows),
            "parser_failure": parser_failure is not None,
            "source_changed_during_scan": not source_unchanged,
        },
    }
    profile_path = destination / f"profile-{dataset_hash[:16]}-{mode}.json"
    profile["profile_file"] = profile_path.name
    _write_json(profile_path, profile)
    return profile


def validate_profile_structure(
    connection: sqlite3.Connection, profile: dict[str, Any]
) -> None:
    """Validate full-scan structure while permitting a flagged duplicate count."""
    blockers = profile.get("benchmark_blockers", {})
    if not profile.get("complete_scan"):
        raise ValueError("operation requires a complete full-scan profile")
    non_duplicate_blockers = {
        key: value
        for key, value in blockers.items()
        if key != "duplicate_extra_rows" and value
    }
    if non_duplicate_blockers:
        raise ValueError(
            f"profile has invalid structural findings: {non_duplicate_blockers}"
        )
    if not {"observation_keys", "market_day"}.issubset(
        {_row[0] for _row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
    ):
        raise ValueError("profile database is missing required tables")


def validate_profile_database(
    connection: sqlite3.Connection, profile: dict[str, Any]
) -> None:
    """Fail closed before benchmarking invalid, duplicate, or partial input."""
    validate_profile_structure(connection, profile)
    blockers = profile.get("benchmark_blockers", {})
    if any(blockers.values()):
        raise ValueError(f"benchmark blocked by profile findings: {blockers}")
