# Stage 2: structural profile and persistence baselines

The Stage 2 implementation is separate from the legacy notebook and training
script. It reads the local daily chart CSV in 2,000-row pandas chunks, aggregates
key and market/date data into a disk-backed SQLite database, and records the
source SHA-256. The default SQLite cache is 8 MiB. Smoke mode is a capped row
scan and is always marked partial; only a complete full scan can be used to
freeze or run a benchmark. Raw input is never rewritten.

Run the small synthetic tests before processing the real snapshot:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Run the full structural profile (no training or model loading):

```powershell
.\.venv\Scripts\python.exe -m spotify_forecast profile `
  --source spotify_data\charts_songs_daily.csv `
  --output-dir artifacts\stage2\profile `
  --mode full `
  --chunk-rows 2000
```

Inspect the generated profile's blockers before benchmarking. Invalid records,
partial scans, source changes, and parser failures block structural freezing.
Duplicate keys are also a benchmark blocker; the date/market scope may still be
frozen for auditability, but the configuration is explicitly marked ineligible.
No rows are silently discarded or deduplicated.

Freeze date windows and markets from structural coverage before computing any
forecast errors:

```powershell
.\.venv\Scripts\python.exe -m spotify_forecast freeze `
  --profile artifacts\stage2\profile\<profile-file>.json `
  --output-dir artifacts\stage2\evaluation
```

The frozen v1 policy requires 90 development target dates in two adjacent
windows (60 and 30 days), followed by a 28-day final holdout, all from the
latest contiguous date run, with seven days of pre-development history
retained. It includes every market with at least 80% of development origin dates
and at least 18 active origin dates. This is a structural rule, not a
performance-based selection rule. If the snapshot cannot support these
requirements, freezing stops rather than inventing dates.

Run persistence baselines only after inspecting and retaining the frozen
configuration and split manifest:

```powershell
.\.venv\Scripts\python.exe -m spotify_forecast benchmark `
  --profile artifacts\stage2\profile\<profile-file>.json `
  --config artifacts\stage2\evaluation\evaluation-v1.json `
  --output-dir artifacts\stage2\results
```

Candidates come only from the origin-date market chart. Persistence uses
`target_date - 1`; seasonal persistence uses exactly `target_date - 7` and
abstains when that calendar date is absent. Earlier development observations may
be used by later development origins in this rolling one-step evaluation. The
final holdout is reserved and never queried for predictions or errors.

Metrics are conditional on an observed target chart label. Missing labels remain
missing and are counted with target market-date presence reported separately.
MAE and RMSE use original stream units. WAPE is
`sum(abs(actual - prediction)) / sum(abs(actual))`; it is undefined when the
denominator is zero. R² is undefined with fewer than two scored rows or a
constant target. Persistence's all-labeled score and both methods' common-
support scores are reported separately. Generated databases and row-level
predictions are ignored by Git; the profile and prediction summaries must not
be mistaken for a benchmark of the legacy model.

## Completed local profile

The full profile completed on the local snapshot. Its aggregate evidence is in
`artifacts/stage2/profile/profile-81316e91f70fd5f6-full.json`; the compressed
market/date row-count table and disk-backed SQLite profile database are beside
it. The profile uses two source passes: a streaming SHA-256 pass, then the
chunked parser/validator/aggregator pass.

| Check | Observed result |
|---|---:|
| Source | `charts_songs_daily.csv`, 10,524,850,335 bytes |
| Source mtime (UTC) | 2026-05-21 20:41:12 |
| SHA-256 | `81316e91f70fd5f6786ea7dbdee1d291a6c574bcf00b3530b8aae90cbef0a2c0` |
| Rows scanned | 42,757,018 |
| Valid key/date rows | 42,757,018 |
| Invalid URI, market, date, or stream rows | 0 |
| Parser failures | 0 |
| Unique `(uri, country, date)` keys | 42,756,826 |
| Duplicate key groups / extra rows | 192 / 192 |
| Duplicate groups with conflicting valid streams | 0 |
| Market/date groups | 227,015 |
| Observed calendar dates | 3,427; 2017-01-01 through 2026-05-20 |
| Missing dates in the global observed-date sequence | 0 |
| Markets / eligible markets | 73 / 71 |
| Exact previous-day / seven-day history available | 39,934,385 / 37,223,727 keys |
| Full-scan runtime | 10,946.425 seconds (about 3 h 2 min) |

The market/date count export is 662,694 bytes compressed; the SQLite profile
database is 5,480,419,328 bytes. Both remain ignored local artifacts.
The source was unchanged during the scan. Each chunk held at most 2,000 rows;
the SQLite cache was capped at 8 MiB, with transactions committed every 25
chunks. At scan start, available physical memory was about 656 MiB and free
disk space was about 665 GiB. A sampled process working set during the scan was
about 74 MiB; it is not a measured peak. The full profile is disk-backed and no
set of all row keys was retained in memory.

The `streams` column was validated as finite, nonnegative numeric values. The
snapshot contains no separate data dictionary proving a more specific unit
interpretation. The local loader identifies Kaggle dataset
`gonzalopezgil/spotify-charts-daily-updated` as a candidate source, but the
snapshot version and dataset-specific license remain unknown.

## Frozen scope and benchmark status

Before any forecast errors were computed, the structural rules selected all 71
markets with 90 of 90 development origin dates. The frozen configuration is
`artifacts/stage2/evaluation/evaluation-v1.json`; its split manifest is
`artifacts/stage2/evaluation/split-manifest-v1.json`.
Frozen configuration SHA-256:
`3af5e686b936c55fb1ca57081f1b2f00aac133b8bc29f138144e8f9f91777342`.

| Partition | Target-date window | Dates | Status |
|---|---|---:|---|
| Development 1 | 2026-01-23–2026-03-23 | 60 | Frozen; not scored |
| Development 2 | 2026-03-24–2026-04-22 | 30 | Frozen; not scored |
| Final holdout | 2026-04-23–2026-05-20 | 28 | Reserved; not queried or scored |

**No real-data baseline errors or prediction artifacts were produced.** The 192
duplicate keys violate the foundation's unique-key contract. They have no
conflicting valid stream values, but this does not authorize silent
deduplication. The profile records the blocker, the frozen configuration is
marked ineligible, and the benchmark command refuses to proceed. No target
distribution was explored and no holdout predictions or errors were generated.

Exact executed commands:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe examples\synthetic_forecast.py
.\.venv\Scripts\python.exe -m spotify_forecast profile --source spotify_data\charts_songs_daily.csv --output-dir artifacts\stage2\profile --mode full --chunk-rows 2000
.\.venv\Scripts\python.exe -m spotify_forecast freeze --profile artifacts\stage2\profile\profile-81316e91f70fd5f6-full.json --output-dir artifacts\stage2\evaluation
```

The final full suite passed **28 tests**. The synthetic example completed.
The profile command completed successfully, and the freeze command wrote the
versioned configuration and manifest. The benchmark command was intentionally
not run.

The smallest next step is to approve and implement an explicit duplicate policy:
collapse only identical duplicate keys with matching observed streams while
preserving a count/audit record, and continue to block any conflicting-value
group. Re-profile the immutable source under that explicit policy, then run the
frozen development-only baselines; do not score the reserved holdout.
