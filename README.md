# Next Play · Spotify chart forecasts

Predict next-day chart streams, estimate the chance a song stays on the chart and explore uncertainty. The local dashboard refreshes the latest published **Global, UK and US** charts. No Spotify credentials or audio downloads are required.

## Run the dashboard

Use Python 3.11–3.14 with an isolated environment. The trained LightGBM text models are included.

```shell
python -m pip install -e ".[test]"
spotify-live
```

Open the printed loopback URL if your browser does not open automatically. Search by artist, track title, track ID or Spotify link. Switch charts, sort by expected growth and inspect the prediction interval for a song. Run `spotify-live --market gb --snapshot forecast.html` to save an offline view of one market. Stop the local server with Ctrl+C.

[Kworb daily charts](https://kworb.net/spotify/country/global_daily.html) provide the source date, daily chart counts and reported daily changes. This is an on-demand prediction based on published charts, with a five-minute cache. It does not expose real-time Spotify play counts. Missing changes stay missing. The parser requires 200 ranked slots, excludes blank redundant entries with an earlier valid ID, and rejects conflicting duplicates. It reports the origin and target dates, stale inputs, duplicate omissions and holiday-season uncertainty. Feed availability and format can change.

## Results on the reserved 28 days

The final evaluation ran after the features, loss function and intervals were fixed. **363,674 of 393,605** track-market forecasts had a reported next-day stream count between 23 April and 20 May 2026. That is 92.40% coverage across 71 markets. Errors use only those known counts. An absent chart entry does not imply zero streams.

| Model | MAE in streams | WAPE | RMSE | MAE reduction vs yesterday |
|---|---:|---:|---:|---:|
| Repeat yesterday | 5,985 | 6.81% | 41,113 | — |
| Daily chart inputs | 4,404 | 5.01% | 19,711 | 26.4% |
| Seven-day history | 4,169 | 4.74% | 19,868 | 30.3% |

The full model beat yesterday in 70 of 71 markets. Its MAE on common weekly-history rows was 3,822 versus 8,764 for the same weekday a week earlier. A separate retention classifier scored **0.920 ROC-AUC** and **0.0507 Brier** on all origin candidates. The 90% intervals covered 91.2% of observed results for the full model and 91.5% for daily inputs. These historical results do not establish performance on the external feed, exceptional releases or other seasons.

[Results by market](reports/holdout.json) · [Notebook](duration_forecaster.ipynb) · [Model settings](src/spotify_forecast/assets/models.json)

## How the forecasts work

1. Select tracks on the origin chart. Align observations by URI, market and exact date. Features never require a target row. Use every available observation up to the origin, advancing one day at a time.
2. Predict change in log-one-plus streams with LightGBM. Daily inputs include market, known target weekday, current streams, recent change, median market change and relative position. The historical model adds five earlier changes, coverage and volatility. The live model derives prior values from the chart's daily changes. Feed differences can affect these inputs.
3. Fit on 23 January–23 March 2026. Compare absolute and squared loss on 24 March–8 April. Estimate 90% bands on 9–22 April from absolute log errors grouped by recent history availability and chart position. Preserve the later window for evaluation. These intervals are empirical, with no guaranteed coverage under shifts.
4. Train a separate classifier for presence on the next chart. Stream forecasts are conditional on continued chart membership. The project does not predict lifetime chart duration or all streams of uncharted songs.

## Reproduction

The earlier [structural profile](docs/stage2_baselines.md) describes the 42.76-million-row snapshot and the earlier v1 baseline blocker. The new training path uses the same [frozen market and date definitions](src/spotify_forecast/assets/dates.json). It requires a complete matching profile. Within each key, all stream values must be valid and identical. Count redundant copies, fail on conflicts and report the counts. There were no duplicate extras inside the selected windows. The original v1 benchmark remains strict.

Use the source snapshot documented in the profile, then run the profile command from that guide. The raw data and profile database are excluded from Git. The exact source version and its redistribution terms remain unverified. A new source hash requires a separately reviewed split manifest. The included dashboard needs neither archive.

```shell
python -m pytest -q
python train_model.py
python train_model.py --evaluate
```

The last command refits before reproducing the already evaluated window. It is no longer an untouched test for future tuning. Use later dates for new comparisons. Training stores native text models with checksums. No pickles, personal credentials, CSV rows or recently fetched chart snapshots are committed.

The old repository name is retained for existing links. The original one-market sample, overlapping validation dates and test-selected XGBoost results are superseded. The old saved scores are historical and cannot be compared directly to the 71-market results.
