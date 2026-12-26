"""Frozen date-scope selection and development-only persistence evaluation."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import sqlite3
import time
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from .data import (
    attach_evaluation_labels,
    forecast_requests_from_origin_chart,
)
from .features import build_forecast_features
from .profiling import validate_profile_database, validate_profile_structure

EVALUATION_SCHEMA_VERSION = 1
DEVELOPMENT_DATE_COUNTS = (60, 30)
FINAL_HOLDOUT_DAYS = 28
MARKET_COVERAGE_FRACTION = 0.80
MIN_MARKET_ACTIVE_DAYS = 18
BENCHMARK_BATCH_ROWS = 2_000
PREDICTION_COLUMNS = (
    "uri",
    "country",
    "origin_date",
    "target_date",
    "target_market_date_observed",
    "target_streams",
    "label_available",
    "persistence_prediction",
    "seasonal_persistence_prediction",
    "lag_1_available",
    "lag_7_available",
    "history_coverage",
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite frozen evidence: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def _profile_database_path(profile_path: Path, profile: dict[str, Any]) -> Path:
    database = Path(profile["scan"]["sqlite_database"])
    return database if database.is_absolute() else profile_path.parent / database


def _contiguous_suffix(dates: list[str], needed: int) -> list[str]:
    if len(dates) < needed:
        raise ValueError(f"need at least {needed} observed calendar dates")
    suffix = [dates[-1]]
    for candidate in reversed(dates[:-1]):
        if date.fromisoformat(suffix[-1]) - date.fromisoformat(candidate) != timedelta(days=1):
            break
        suffix.append(candidate)
    suffix.reverse()
    if len(suffix) < needed:
        raise ValueError(
            f"latest contiguous date run has {len(suffix)} days; {needed} are required"
        )
    return suffix


def freeze_evaluation_plan(
    profile_path: str | Path, output_dir: str | Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Choose date windows and markets from structural coverage only."""
    profile_file = Path(profile_path).resolve()
    profile = json.loads(profile_file.read_text(encoding="utf-8"))
    database_path = _profile_database_path(profile_file, profile)
    if not database_path.is_file():
        raise FileNotFoundError(database_path)
    connection = sqlite3.connect(database_path)
    try:
        validate_profile_structure(connection, profile)
        dates = profile["coverage"]["observed_dates"]
        dev_days = sum(DEVELOPMENT_DATE_COUNTS)
        target_days = dev_days + FINAL_HOLDOUT_DAYS
        suffix = _contiguous_suffix(dates, target_days + 7)
        target_dates = suffix[-target_days:]
        dev_dates = target_dates[:dev_days]
        holdout_dates = target_dates[dev_days:]
        dev_origin_dates = [
            (date.fromisoformat(value) - timedelta(days=1)).isoformat()
            for value in dev_dates
        ]
        if any(value not in set(dates) for value in dev_origin_dates):
            raise ValueError("development origin history is incomplete")

        first_dev = date.fromisoformat(dev_dates[0])
        first_seasonal = first_dev - timedelta(days=7)
        if first_seasonal.isoformat() not in set(dates):
            raise ValueError("seven-day history before development is unavailable")

        origin_start, origin_end = dev_origin_dates[0], dev_origin_dates[-1]
        market_rows = connection.execute(
            """
            SELECT country, count(*) AS active_days
            FROM market_day
            WHERE date BETWEEN ? AND ?
            GROUP BY country
            ORDER BY country
            """,
            (origin_start, origin_end),
        ).fetchall()
        required_active_days = max(
            MIN_MARKET_ACTIVE_DAYS,
            math.ceil(len(dev_origin_dates) * MARKET_COVERAGE_FRACTION),
        )
        markets = [
            {"country": country, "active_origin_days": int(active_days)}
            for country, active_days in market_rows
            if active_days >= required_active_days
        ]
        if not markets:
            raise ValueError(
                "no market meets the frozen minimum origin-date coverage rule"
            )

        dev_periods: list[dict[str, str]] = []
        cursor = 0
        for index, count in enumerate(DEVELOPMENT_DATE_COUNTS, start=1):
            window_dates = dev_dates[cursor : cursor + count]
            dev_periods.append(
                {
                    "name": f"development_{index}",
                    "start": window_dates[0],
                    "end": window_dates[-1],
                    "target_dates": window_dates,
                }
            )
            cursor += count
        plan = {
            "schema_version": EVALUATION_SCHEMA_VERSION,
            "configuration_id": "spotify-streams-development-v1",
            "profile_sha256": profile["source"]["sha256"],
            "market_scope": [item["country"] for item in markets],
            "market_selection": {
                "rule": (
                    "Include every market with at least 80% of development "
                    "origin dates and at least 18 active origin dates."
                ),
                "required_active_origin_days": required_active_days,
                "structural_coverage_only": True,
            },
            "development_periods": dev_periods,
            "final_holdout": {
                "start": holdout_dates[0],
                "end": holdout_dates[-1],
                "target_dates": holdout_dates,
                "reserved_not_evaluated": True,
            },
            "candidate_rule": "Tracks present in each exact origin-date market chart.",
            "target_rule": "target_date = origin_date + one calendar day.",
            "baseline_rules": {
                "persistence": "Streams observed at origin_date = target_date - 1 day.",
                "seasonal_persistence": (
                    "Streams observed at target_date - 7 calendar days "
                    "(origin_date - 6 days)."
                ),
                "seasonal_missing_policy": "Abstain when that exact date is unavailable.",
            },
            "evaluation_protocol": (
                "Daily rolling one-step evaluation: earlier development observations "
                "are available at later development origins; no holdout observations "
                "are queried or scored."
            ),
            "benchmark_eligibility": {
                "eligible": not any(profile["benchmark_blockers"].values()),
                "blockers": profile["benchmark_blockers"],
                "execution_policy": (
                    "Do not benchmark until every profile blocker has a justified "
                    "handling policy."
                ),
            },
            "history_requirement": {
                "first_development_target_date": dev_dates[0],
                "required_target_minus_7_date": first_seasonal.isoformat(),
                "retained_before_development": True,
            },
        }
        canonical = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
        plan["configuration_sha256"] = hashlib.sha256(canonical).hexdigest()

        date_accounting = []
        market_placeholders = ",".join("?" for _ in plan["market_scope"])
        for period in dev_periods + [
            {
                "name": "final_holdout",
                "start": holdout_dates[0],
                "end": holdout_dates[-1],
                "target_dates": holdout_dates,
            }
        ]:
            origin_first = (
                date.fromisoformat(period["start"]) - timedelta(days=1)
            ).isoformat()
            origin_last = (
                date.fromisoformat(period["end"]) - timedelta(days=1)
            ).isoformat()
            origin_counts = connection.execute(
                f"""
                SELECT coalesce(sum(row_count), 0), count(*)
                FROM market_day
                WHERE country IN ({market_placeholders})
                  AND date BETWEEN ? AND ?
                """,
                (*plan["market_scope"], origin_first, origin_last),
            ).fetchone()
            target_counts = connection.execute(
                f"""
                SELECT coalesce(sum(row_count), 0), count(*)
                FROM market_day
                WHERE country IN ({market_placeholders})
                  AND date BETWEEN ? AND ?
                """,
                (*plan["market_scope"], period["start"], period["end"]),
            ).fetchone()
            date_accounting.append(
                {
                    "period": period["name"],
                    "target_start": period["start"],
                    "target_end": period["end"],
                    "target_dates": len(period["target_dates"]),
                    "origin_chart_rows": int(origin_counts[0]),
                    "active_market_origin_dates": int(origin_counts[1]),
                    "row_counts_include_duplicate_key_extras": bool(
                        profile["duplicates"]["duplicate_extra_rows"]
                    ),
                    "observed_target_rows": int(target_counts[0]),
                    "active_market_target_dates": int(target_counts[1]),
                    "holdout_errors_computed": False,
                }
            )
        manifest = {
            "schema_version": EVALUATION_SCHEMA_VERSION,
            "configuration_sha256": plan["configuration_sha256"],
            "source_sha256": profile["source"]["sha256"],
            "selected_markets": markets,
            "date_accounting": date_accounting,
            "development_target_dates": dev_dates,
            "final_holdout_target_dates": holdout_dates,
            "history_dates_retained_before_development": [
                (first_dev - timedelta(days=7)).isoformat(),
                (first_dev - timedelta(days=1)).isoformat(),
            ],
            "holdout_evaluation": "not executed",
        }
    finally:
        connection.close()

    destination = Path(output_dir).resolve()
    _write_json(destination / "evaluation-v1.json", plan)
    _write_json(destination / "split-manifest-v1.json", manifest)
    return plan, manifest


def _new_metric_state() -> dict[str, float | int]:
    return {
        "n": 0,
        "absolute_error_sum": 0.0,
        "squared_error_sum": 0.0,
        "absolute_target_sum": 0.0,
        "target_mean": 0.0,
        "target_m2": 0.0,
    }


def _add_metric(state: dict[str, float | int], actual: float, prediction: float) -> None:
    error = actual - prediction
    state["n"] += 1
    state["absolute_error_sum"] += abs(error)
    state["squared_error_sum"] += error * error
    state["absolute_target_sum"] += abs(actual)
    n = int(state["n"])
    delta = actual - float(state["target_mean"])
    state["target_mean"] = float(state["target_mean"]) + delta / n
    state["target_m2"] = float(state["target_m2"]) + delta * (
        actual - float(state["target_mean"])
    )


def _finish_metric(state: dict[str, float | int]) -> dict[str, Any]:
    n = int(state["n"])
    if n == 0:
        return {
            "scored_observations": 0,
            "mae": None,
            "rmse": None,
            "wape": None,
            "r2": None,
        }
    absolute_target_sum = float(state["absolute_target_sum"])
    target_m2 = float(state["target_m2"])
    return {
        "scored_observations": n,
        "mae": float(state["absolute_error_sum"]) / n,
        "rmse": math.sqrt(float(state["squared_error_sum"]) / n),
        "wape": (
            float(state["absolute_error_sum"]) / absolute_target_sum
            if absolute_target_sum
            else None
        ),
        "r2": (
            1.0 - float(state["squared_error_sum"]) / target_m2
            if n >= 2 and target_m2 > 0
            else None
        ),
    }


def calculate_metric_values(
    actual: pd.Series, predicted: pd.Series
) -> dict[str, Any]:
    """Reconstruct standard metrics; missing labels/predictions are excluded."""
    pair = pd.DataFrame({"actual": actual, "predicted": predicted}).dropna()
    state = _new_metric_state()
    for row in pair.itertuples(index=False):
        _add_metric(state, float(row.actual), float(row.predicted))
    result = _finish_metric(state)
    result["wape_formula"] = "sum(abs(actual - prediction)) / sum(abs(actual))"
    result["wape_zero_denominator"] = "undefined (null) when sum(abs(actual)) is zero"
    return result


def _load_plan(path: Path, profile: dict[str, Any]) -> dict[str, Any]:
    plan = json.loads(path.read_text(encoding="utf-8"))
    expected_hash = plan.pop("configuration_sha256", None)
    canonical = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    actual_hash = hashlib.sha256(canonical).hexdigest()
    plan["configuration_sha256"] = expected_hash
    if expected_hash != actual_hash:
        raise ValueError("frozen evaluation configuration hash does not match contents")
    if plan["profile_sha256"] != profile["source"]["sha256"]:
        raise ValueError("evaluation configuration is for a different source snapshot")
    return plan


def _build_evaluated_batch(
    connection: sqlite3.Connection,
    origin_rows: list[tuple[str, str, str, float]],
    origin_date: str,
    target_date: str,
    market_dates: set[str],
) -> pd.DataFrame:
    origin_chart = pd.DataFrame(
        origin_rows, columns=["uri", "country", "date", "streams"]
    )
    requests = forecast_requests_from_origin_chart(origin_chart)
    connection.execute("DELETE FROM candidates")
    connection.executemany(
        "INSERT INTO candidates (uri, country, origin_date) VALUES (?, ?, ?)",
        [
            (row.uri, row.country, origin_date)
            for row in requests.itertuples(index=False)
        ],
    )
    history_rows = connection.execute(
        """
        SELECT observation.uri, observation.country, observation.date,
               observation.min_streams
        FROM candidates AS request
        JOIN observation_keys AS observation
          ON observation.uri = request.uri
         AND observation.country = request.country
         AND observation.date IN (
             request.origin_date, date(request.origin_date, '-6 days')
         )
        """,
    ).fetchall()
    history = pd.DataFrame(
        history_rows, columns=["uri", "country", "date", "streams"]
    )
    features = build_forecast_features(history, requests)
    labels_rows = connection.execute(
        """
        SELECT observation.uri, observation.country, observation.date,
               observation.min_streams
        FROM candidates AS request
        JOIN observation_keys AS observation
          ON observation.uri = request.uri
         AND observation.country = request.country
         AND observation.date = ?
        """,
        (target_date,),
    ).fetchall()
    labels = pd.DataFrame(
        labels_rows, columns=["uri", "country", "date", "streams"]
    )
    evaluation_labels = attach_evaluation_labels(features, labels)
    evaluated = features.merge(
        evaluation_labels,
        on=["uri", "country", "origin_date", "target_date"],
        how="left",
        validate="one_to_one",
        sort=False,
    )
    evaluated["persistence_prediction"] = evaluated[
        "streams_lag_1_calendar_day"
    ]
    evaluated["seasonal_persistence_prediction"] = evaluated[
        "streams_lag_7_calendar_days"
    ]
    evaluated["target_market_date_observed"] = evaluated["country"].isin(
        market_dates
    )
    evaluated["label_available"] = evaluated["target_streams"].notna()
    return evaluated


def run_development_benchmark(
    profile_path: str | Path,
    configuration_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Run persistence baselines for frozen development dates only."""
    profile_file = Path(profile_path).resolve()
    profile = json.loads(profile_file.read_text(encoding="utf-8"))
    plan = _load_plan(Path(configuration_path).resolve(), profile)
    database_path = _profile_database_path(profile_file, profile).resolve()
    connection = sqlite3.connect(f"{database_path.as_uri()}?mode=ro", uri=True)
    try:
        validate_profile_database(connection, profile)
        holdout_dates = set(plan["final_holdout"]["target_dates"])
        development_dates = [
            target
            for period in plan["development_periods"]
            for target in period["target_dates"]
        ]
        if holdout_dates.intersection(development_dates):
            raise ValueError("development and final holdout dates overlap")
        if not plan["final_holdout"]["reserved_not_evaluated"]:
            raise ValueError("configuration does not reserve an unevaluated holdout")
        scope = plan["market_scope"]
        if not scope:
            raise ValueError("frozen market scope is empty")
        output = Path(output_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)
        if any(output.glob("development-predictions-*.csv.gz")):
            raise FileExistsError("development prediction output already exists")
        prediction_path = output / "development-predictions-v1.csv.gz"
        coverage: dict[tuple[str, str], dict[str, int]] = defaultdict(
            lambda: {
                "origin_generated_candidates": 0,
                "observed_target_labels": 0,
                "persistence_prediction_available": 0,
                "seasonal_prediction_available": 0,
                "scored_persistence_all": 0,
                "scored_persistence_common": 0,
                "scored_seasonal_common": 0,
                "target_market_date_absent_candidates": 0,
                "missing_labels_on_observed_market_dates": 0,
                "missing_labels_on_absent_market_dates": 0,
            }
        )
        metric_states: dict[tuple[str, str, str, str], dict[str, float | int]] = {}
        period_for_date = {
            target: period["name"]
            for period in plan["development_periods"]
            for target in period["target_dates"]
        }
        connection.execute(
            """
            CREATE TEMP TABLE candidates (
                uri TEXT NOT NULL,
                country TEXT NOT NULL,
                origin_date TEXT NOT NULL,
                PRIMARY KEY (uri, country, origin_date)
            ) WITHOUT ROWID
            """
        )
        rows_written = 0
        benchmark_started = time.monotonic()
        with gzip.open(prediction_path, "wt", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=PREDICTION_COLUMNS)
            writer.writeheader()
            for target_text in development_dates:
                if target_text in holdout_dates:
                    raise AssertionError("holdout date reached benchmark loop")
                target_date = date.fromisoformat(target_text)
                origin_text = (target_date - timedelta(days=1)).isoformat()
                period_name = period_for_date[target_text]
                placeholders = ",".join("?" for _ in scope)
                origin_cursor = connection.execute(
                    f"""
                    SELECT uri, country, date, min_streams
                    FROM observation_keys
                    WHERE date = ? AND country IN ({placeholders})
                    ORDER BY country, uri
                    """,
                    (origin_text, *scope),
                )
                market_dates = {
                    country
                    for (country,) in connection.execute(
                        f"""
                        SELECT country FROM market_day
                        WHERE date = ? AND country IN ({placeholders})
                        """,
                        (target_text, *scope),
                    ).fetchall()
                }
                while origin_batch := origin_cursor.fetchmany(BENCHMARK_BATCH_ROWS):
                    evaluated = _build_evaluated_batch(
                        connection,
                        origin_batch,
                        origin_text,
                        target_text,
                        market_dates,
                    )
                    rows_written += len(evaluated)
                    for row in evaluated.itertuples(index=False):
                        writer.writerow(
                            {
                                column: getattr(row, column)
                                for column in PREDICTION_COLUMNS
                            }
                        )
                        country = row.country
                        label_available = bool(row.label_available)
                        seasonal_available = bool(row.lag_7_available)
                        persistence_available = bool(row.lag_1_available)
                        market_present = bool(row.target_market_date_observed)
                        keys = [
                            (period_name, country),
                            (period_name, "__POOLED__"),
                        ]
                        for group in keys:
                            totals = coverage[group]
                            totals["origin_generated_candidates"] += 1
                            totals["observed_target_labels"] += int(label_available)
                            totals["persistence_prediction_available"] += int(
                                persistence_available
                            )
                            totals["seasonal_prediction_available"] += int(
                                seasonal_available
                            )
                            if not market_present:
                                totals["target_market_date_absent_candidates"] += 1
                            if not label_available:
                                if market_present:
                                    totals[
                                        "missing_labels_on_observed_market_dates"
                                    ] += 1
                                else:
                                    totals[
                                        "missing_labels_on_absent_market_dates"
                                    ] += 1
                        if not label_available:
                            continue
                        actual = float(row.target_streams)
                        persistence = float(row.persistence_prediction)
                        for group in keys:
                            coverage[group]["scored_persistence_all"] += 1
                            state_key = (
                                period_name,
                                group[1],
                                "persistence",
                                "all_labeled",
                            )
                            _add_metric(
                                metric_states.setdefault(
                                    state_key, _new_metric_state()
                                ),
                                actual,
                                persistence,
                            )
                        if seasonal_available:
                            seasonal = float(row.seasonal_persistence_prediction)
                            for group in keys:
                                coverage[group]["scored_persistence_common"] += 1
                                coverage[group]["scored_seasonal_common"] += 1
                                for baseline, prediction in (
                                    ("persistence", persistence),
                                    ("seasonal_persistence", seasonal),
                                ):
                                    state_key = (
                                        period_name,
                                        group[1],
                                        baseline,
                                        "common_support",
                                    )
                                    _add_metric(
                                        metric_states.setdefault(
                                            state_key, _new_metric_state()
                                        ),
                                        actual,
                                        prediction,
                                    )

        metric_rows = []
        for (period_name, market, baseline, support), state in sorted(
            metric_states.items()
        ):
            metric_rows.append(
                {
                    "period": period_name,
                    "market": market,
                    "baseline": baseline,
                    "support": support,
                    **_finish_metric(state),
                }
            )
        coverage_rows = []
        for (period_name, market), values in sorted(coverage.items()):
            candidates = values["origin_generated_candidates"]
            values["label_availability_rate"] = (
                values["observed_target_labels"] / candidates if candidates else 0.0
            )
            coverage_rows.append(
                {"period": period_name, "market": market, **values}
            )
    finally:
        connection.close()

    elapsed = round(time.monotonic() - benchmark_started, 3)
    metrics = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "configuration_sha256": plan["configuration_sha256"],
        "source_sha256": profile["source"]["sha256"],
        "development_dates_evaluated": len(development_dates),
        "holdout_dates_evaluated": 0,
        "holdout_predictions_generated": 0,
        "candidate_prediction_rows_saved": rows_written,
        "prediction_file": prediction_path.name,
        "runtime_seconds": elapsed,
        "benchmark_batch_rows": BENCHMARK_BATCH_ROWS,
        "wape_formula": "sum(abs(actual - prediction)) / sum(abs(actual))",
        "wape_zero_denominator": "undefined (null) when sum(abs(actual)) is zero",
        "coverage": coverage_rows,
        "metrics": metric_rows,
    }
    metrics_path = output / "development-metrics-v1.json"
    _write_json(metrics_path, metrics)
    return metrics
