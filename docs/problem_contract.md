# Spotify streams forecasting contract

## Forecast question

For each `(uri, country)` present in a selected latest-available origin-date chart,
forecast its observed chart `streams` value for the next calendar date:

```text
target_date = origin_date + 1 calendar day
```

This is a next-day streams forecast for **origin-chart candidates**, not song
duration, chart survival, or a forecast for every track whether or not it charts.
Future chart membership must never be used to decide which candidates are served.

## Information cutoff and feature contract

The historical data records dates but does not establish when each chart becomes
available. For this foundation only, the explicit **historical date-based
availability assumption** is that records dated on or before `origin_date` are
available at the origin cutoff. This assumption is unverified and does not
establish live forecasting or real-time availability.

Inputs are limited to validated historical observations and an explicit forecast
request containing `uri`, `country`, and `origin_date`. The target date is
derived by the feature builder; a target row or target label is not required.
Features are restricted to:

- observed streams exactly on `target_date - 1 calendar day`;
- observed streams exactly on `target_date - 7 calendar days`;
- a separate availability flag for each lag; and
- the fraction of these two lags that are available.

Calendar gaps stay missing. A previous observed row is not a substitute for
yesterday, and missing chart membership is not converted to zero streams. No
target-day streams, rank, chart tenure, or other information unavailable at the
origin cutoff may enter the feature frame. `uri`, `country`, and dates identify
requests and outputs; they are not model features.

## Historical evaluation labels

Evaluation requests are constructed from a selected origin-date chart snapshot.
The evaluation label is attached separately by exact `(uri, country,
target_date)` match. A label is available only when that target date has an
observed chart streams record. Missing target chart entries are **not zero-stream
labels**.

Report label availability (eligible labeled candidates divided by all
origin-chart candidates) separately from model metrics. Metrics are conditional
on the target having an observed chart streams label and therefore do not
establish accuracy for off-chart tracks or all Spotify streams.

## Validation and temporal partitions

Observations must have nonempty string keys, valid timezone-naive calendar dates,
finite nonnegative observed streams, and unique `(uri, country, date)` keys.
Forecast requests must be unique by `(uri, country, origin_date)`. The date
splitter accepts explicit inclusive development windows and a final holdout
window. All rows on a date stay together; development windows and the holdout
must be strictly ordered and non-overlapping.

Real-data date windows and eligible markets are chosen only after a complete
structural profile. The Stage 2 protocol freezes a versioned development/final
holdout configuration from date and market coverage before calculating any
forecast errors. It partitions by target date and does not compute final-holdout
predictions or errors. Missing target labels and absent market-date coverage are
reported separately where the snapshot permits that distinction.

## Implemented foundation and synthetic example

The reusable implementation is in `src/spotify_forecast/`. The synthetic
example builds a request from an origin chart, constructs features without using
the target-day row, and attaches an observed target label in a separate result:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe examples\synthetic_forecast.py
```

Focused synthetic tests run with:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The legacy notebook and standalone training script are not wired to this
foundation. Their historical results are not revalidated by it. The separate
Stage 2 benchmark compares persistence baselines only on development dates; it
does not tune a learned model or establish final-holdout performance. The
current local snapshot's full profile found duplicate observation keys, so its
real-data benchmark remains blocked pending an explicit handling policy.
