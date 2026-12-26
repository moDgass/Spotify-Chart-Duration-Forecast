"""Complete-calendar-date development and final-holdout partitioning."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from .data import _parse_daily_dates, _parse_date_boundary

DatePeriod = tuple[object, object]


@dataclass(frozen=True)
class DateSplit:
    """Development windows, final holdout, and rows outside configured windows."""

    development: tuple[pd.DataFrame, ...]
    final_holdout: pd.DataFrame
    excluded: pd.DataFrame


def _validated_period(period: DatePeriod, name: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    if len(period) != 2:
        raise ValueError(f"{name} must be a (start_date, end_date) pair")
    start = _parse_date_boundary(period[0], f"{name}.start")
    end = _parse_date_boundary(period[1], f"{name}.end")
    if start > end:
        raise ValueError(f"{name}.start must be on or before {name}.end")
    return start, end


def split_complete_dates(
    data: pd.DataFrame,
    development_periods: Sequence[DatePeriod],
    final_holdout_period: DatePeriod,
    *,
    date_column: str = "target_date",
) -> DateSplit:
    """Split by inclusive date windows, keeping every date wholly in one set.

    Development windows must be strictly ordered and non-overlapping, and the
    final holdout must start after the last development window ends. Rows outside
    the configured windows are returned explicitly as ``excluded``.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if date_column not in data.columns:
        raise ValueError(f"data is missing required date column: {date_column}")
    if not development_periods:
        raise ValueError("at least one development period is required")

    development_bounds = tuple(
        _validated_period(period, f"development_periods[{index}]")
        for index, period in enumerate(development_periods)
    )
    holdout_start, holdout_end = _validated_period(
        final_holdout_period, "final_holdout_period"
    )
    for previous, current in zip(development_bounds, development_bounds[1:]):
        if previous[1] >= current[0]:
            raise ValueError("development periods must be strictly ordered and non-overlapping")
    if development_bounds[-1][1] >= holdout_start:
        raise ValueError("final holdout must start after all development periods")

    working = data.copy().reset_index(drop=True)
    dates = _parse_daily_dates(working[date_column], f"data.{date_column}")
    assigned = pd.Series(False, index=working.index)
    development = []
    for start, end in development_bounds:
        mask = dates.between(start, end)
        development.append(working.loc[mask].copy())
        assigned |= mask

    holdout_mask = dates.between(holdout_start, holdout_end)
    assigned |= holdout_mask
    return DateSplit(
        development=tuple(development),
        final_holdout=working.loc[holdout_mask].copy(),
        excluded=working.loc[~assigned].copy(),
    )
