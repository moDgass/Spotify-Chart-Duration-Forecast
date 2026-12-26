"""Validation and construction of forecast requests and evaluation labels."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, datetime

import pandas as pd

OBSERVATION_COLUMNS = ("uri", "country", "date", "streams")
REQUEST_COLUMNS = ("uri", "country", "origin_date")
FEATURE_KEY_COLUMNS = ("uri", "country", "origin_date", "target_date")


def _require_columns(frame: pd.DataFrame, required: Sequence[str], name: str) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _validate_keys(frame: pd.DataFrame, columns: Sequence[str], name: str) -> None:
    for column in columns:
        values = frame[column]
        if values.isna().any():
            raise ValueError(f"{name}.{column} cannot be missing")
        if not values.map(lambda value: isinstance(value, str)).all():
            raise ValueError(f"{name}.{column} must contain strings")
        frame[column] = values.str.strip()
        if frame[column].eq("").any():
            raise ValueError(f"{name}.{column} cannot be empty")


def _parse_daily_dates(values: pd.Series, name: str) -> pd.Series:
    if not values.map(
        lambda value: isinstance(value, (str, date, datetime, pd.Timestamp))
    ).all():
        raise ValueError(f"{name} must contain valid calendar dates")
    try:
        parsed = pd.to_datetime(values, errors="coerce", format="mixed")
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must contain valid calendar dates") from error

    if parsed.isna().any():
        raise ValueError(f"{name} must contain valid calendar dates")
    if parsed.dt.tz is not None:
        raise ValueError(f"{name} must use timezone-naive calendar dates")
    normalized = parsed.dt.normalize()
    if parsed.ne(normalized).any():
        raise ValueError(f"{name} must contain dates without times")
    return normalized


def _parse_date_boundary(value: object, name: str) -> pd.Timestamp:
    parsed = _parse_daily_dates(pd.Series([value]), name)
    return pd.Timestamp(parsed.iloc[0])


def validate_observations(observations: pd.DataFrame) -> pd.DataFrame:
    """Validate chart observations and return a normalized, isolated copy.

    Extra columns are intentionally discarded so outcome- or target-day fields
    cannot accidentally become features through this input boundary.
    """
    if not isinstance(observations, pd.DataFrame):
        raise TypeError("observations must be a pandas DataFrame")
    _require_columns(observations, OBSERVATION_COLUMNS, "observations")
    result = observations.loc[:, OBSERVATION_COLUMNS].copy().reset_index(drop=True)

    _validate_keys(result, ("uri", "country"), "observations")
    result["date"] = _parse_daily_dates(result["date"], "observations.date")

    try:
        streams = pd.to_numeric(result["streams"], errors="coerce")
    except (TypeError, ValueError) as error:
        raise ValueError("observations.streams must be finite nonnegative numbers") from error
    if streams.isna().any():
        raise ValueError("observations.streams must be finite nonnegative numbers")
    streams = streams.astype(float)
    if not streams.map(math.isfinite).all() or streams.lt(0).any():
        raise ValueError("observations.streams must be finite nonnegative numbers")
    result["streams"] = streams

    key = ["uri", "country", "date"]
    if result.duplicated(key).any():
        raise ValueError(f"observations must be unique by {tuple(key)}")
    return result


def validate_forecast_requests(requests: pd.DataFrame) -> pd.DataFrame:
    """Validate requests; target dates are derived, never supplied by callers."""
    if not isinstance(requests, pd.DataFrame):
        raise TypeError("requests must be a pandas DataFrame")
    _require_columns(requests, REQUEST_COLUMNS, "requests")
    result = requests.loc[:, REQUEST_COLUMNS].copy().reset_index(drop=True)

    _validate_keys(result, ("uri", "country"), "requests")
    result["origin_date"] = _parse_daily_dates(
        result["origin_date"], "requests.origin_date"
    )
    key = ["uri", "country", "origin_date"]
    if result.duplicated(key).any():
        raise ValueError(f"requests must be unique by {tuple(key)}")
    return result


def forecast_requests_from_origin_chart(origin_chart: pd.DataFrame) -> pd.DataFrame:
    """Create serving candidates from one explicitly selected origin-date chart."""
    chart = validate_observations(origin_chart)
    if chart.empty:
        raise ValueError("origin_chart must contain at least one observation")
    if chart["date"].nunique() != 1:
        raise ValueError("origin_chart must contain observations from exactly one date")
    return validate_forecast_requests(
        chart.loc[:, ["uri", "country", "date"]].rename(
            columns={"date": "origin_date"}
        )
    )


def attach_evaluation_labels(
    features: pd.DataFrame, observations: pd.DataFrame
) -> pd.DataFrame:
    """Return target-date labels separately from generated forecast features.

    Rows without an observed target-date chart record remain present with
    ``label_available=False`` and a missing ``target_streams`` value.
    """
    if not isinstance(features, pd.DataFrame):
        raise TypeError("features must be a pandas DataFrame")
    _require_columns(features, FEATURE_KEY_COLUMNS, "features")
    feature_keys = features.loc[:, FEATURE_KEY_COLUMNS].copy().reset_index(drop=True)
    _validate_keys(feature_keys, ("uri", "country"), "features")
    feature_keys["origin_date"] = _parse_daily_dates(
        feature_keys["origin_date"], "features.origin_date"
    )
    feature_keys["target_date"] = _parse_daily_dates(
        feature_keys["target_date"], "features.target_date"
    )
    if feature_keys["target_date"].ne(
        feature_keys["origin_date"] + pd.Timedelta(days=1)
    ).any():
        raise ValueError("features.target_date must equal origin_date plus one day")
    key = ["uri", "country", "target_date"]
    if feature_keys.duplicated(key).any():
        raise ValueError(f"features must be unique by {tuple(key)}")

    validated_observations = validate_observations(observations)
    labels = validated_observations.rename(
        columns={"date": "target_date", "streams": "target_streams"}
    ).loc[:, ["uri", "country", "target_date", "target_streams"]]
    result = feature_keys.merge(
        labels,
        on=["uri", "country", "target_date"],
        how="left",
        validate="one_to_one",
        sort=False,
    )
    result["label_available"] = result["target_streams"].notna()
    return result
