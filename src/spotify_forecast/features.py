"""Calendar-aligned forecasting features built only from origin-available data."""

from __future__ import annotations

import pandas as pd

from .data import _parse_daily_dates, validate_forecast_requests, validate_observations

LAG_FEATURE_COLUMNS = (
    "streams_lag_1_calendar_day",
    "streams_lag_7_calendar_days",
)

FEATURE_COLUMNS = (
    *LAG_FEATURE_COLUMNS,
    "lag_1_available",
    "lag_7_available",
    "history_coverage",
)


def build_forecast_features(
    historical_observations: pd.DataFrame, forecast_requests: pd.DataFrame
) -> pd.DataFrame:
    """Build exact calendar-lag features without requiring target-day rows.

    Observations after a request's origin date are excluded. A missing calendar
    date remains missing; a prior observed row is never substituted for a lag.
    """
    observations = validate_observations(historical_observations)
    requests = validate_forecast_requests(forecast_requests)
    requests["target_date"] = requests["origin_date"] + pd.Timedelta(days=1)
    requests["_request_id"] = range(len(requests))

    lag_1 = observations.rename(
        columns={"date": "target_date", "streams": "streams_lag_1_calendar_day"}
    )
    lag_1["target_date"] = lag_1["target_date"] + pd.Timedelta(days=1)
    lag_1 = lag_1.loc[
        :, ["uri", "country", "target_date", "streams_lag_1_calendar_day"]
    ]

    lag_7 = observations.rename(
        columns={"date": "target_date", "streams": "streams_lag_7_calendar_days"}
    )
    lag_7["target_date"] = lag_7["target_date"] + pd.Timedelta(days=7)
    lag_7 = lag_7.loc[
        :, ["uri", "country", "target_date", "streams_lag_7_calendar_days"]
    ]

    result = requests.merge(
        lag_1,
        on=["uri", "country", "target_date"],
        how="left",
        validate="one_to_one",
        sort=False,
    ).merge(
        lag_7,
        on=["uri", "country", "target_date"],
        how="left",
        validate="one_to_one",
        sort=False,
    )

    # Calendar-key joins above also exclude future observations: source dates
    # must equal target_date - 1 or target_date - 7, both no later than origin.
    result["lag_1_available"] = result["streams_lag_1_calendar_day"].notna()
    result["lag_7_available"] = result["streams_lag_7_calendar_days"].notna()
    result["history_coverage"] = (
        result["lag_1_available"].astype(float)
        + result["lag_7_available"].astype(float)
    ) / len(LAG_FEATURE_COLUMNS)
    return (
        result.sort_values("_request_id")
        .drop(columns="_request_id")
        .reset_index(drop=True)
    )
