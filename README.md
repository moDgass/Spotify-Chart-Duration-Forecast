# Next Play · Spotify chart forecasts

**[Open the live dashboard ↗](https://modgass.github.io/Spotify-Chart-Duration-Forecast/)** · [UK](https://modgass.github.io/Spotify-Chart-Duration-Forecast/?market=gb) · [US](https://modgass.github.io/Spotify-Chart-Duration-Forecast/?market=us)

Search 16 daily Spotify charts including Global, the UK, US, Australia, Brazil, Canada, France, Germany, Italy, Japan, Mexico, Nigeria, the Philippines, South Africa, South Korea and Spain by song, artist, Spotify link or track ID. Select a track to see its estimated next-day streams, 90% prediction range and probability of staying on the chart. **Copy song link** shares the latest forecast for that track and market. No sign-in, Spotify credentials or installation required.

The [publishing workflow](https://github.com/moDgass/Spotify-Chart-Duration-Forecast/actions/workflows/dashboard.yml) checks [Kworb's daily charts](https://kworb.net/spotify/country/global_daily.html) every two hours. GitHub Actions scores the chart entries and retains a rolling window of dated chart counts. The site displays the source date, forecast date and last successful check in UTC. Predictions change when the daily chart inputs change. Real-time Spotify play counts and tracks beyond these charts are outside the scope of this project.

## Where might this track be in a week?

[Open the US chart in week-ahead mode](https://modgass.github.io/Spotify-Chart-Duration-Forecast/?market=us&horizon=7). Choose **In one week** to see daily streams on the same weekday one week later, conditional on appearing on that chart. The probability allows exits and re-entry between the two dates. The seven-day stream total in Song stats describes the past. The ranking, pinned comparison, CSV, shared links and live forecast checks follow the selected horizon.

Two LightGBM models for each input mode predict the day-seven log change and chart presence directly. No predicted intermediate counts feed the result. Exact market and track IDs determine the cohort on the origin day. Missing target tracks contribute to the presence evaluation only. The website freezes the first estimate for each target and keeps a bounded queue for up to seven days. Forecast checks stay separate by horizon and skip missing target dates.

| Historical day-seven replay | Stream MAE | Reduction vs origin | Presence ROC-AUC | 90% range coverage |
|---|---:|---:|---:|---:|
| Repeat origin count | 8,569 | — | — | — |
| Daily inputs | 7,539 | 12.0% | .869 | 93.2% |
| Seven-day inputs | **7,356** | **14.2%** | **.887** | **93.2%** |

The longer-history model beat persistence in **68 of 71 markets**. Of 393,749 origin appearances, 337,922 also appeared on their exact target day. Training used target dates Jan 29–Mar 23, 2026. Four error bands were calibrated Mar 31–Apr 15. Both boundaries leave seven unused target days, so every label used by either step predates the next step’s first origin. Apr 23–May 20 is the historical period already used in the one-day study. This is a retrospective comparison. The day-seven dashboard checks will accumulate prospectively.

[Results](reports/day-seven.json) · [Training and evaluation](src/spotify_forecast/week.py) · [Model fingerprints](src/spotify_forecast/assets/week.json). With the reviewed source profile, run `python -m spotify_forecast.week PATH_TO_PROFILE_JSON` then repeat with `--evaluate` to score the frozen models.

## Live song stats

Choose a song to see the latest published daily streams, day-over-day change, rank movement, chart days, peak position, seven-day streams and cumulative charted total. New entries and re-entries keep missing changes blank. **Compare this song across charts** follows the same Spotify track ID across the 16 available markets. Each market retains its own reporting date. Global and country charts overlap.

Sort by daily gain, position gain, weekly streams or chart tenure. If a search misses in one chart, try a matching song from another market. Export a CSV of the filtered songs or follow the links to the source chart history and Spotify. Refresh checks the latest dashboard release. The upstream counts are daily snapshots, so an immediate refresh may leave them unchanged.

Chart totals count reported chart appearances. They do not establish lifetime Spotify streams. The displayed 7Day+ indicator comes directly from the source. New statistics are for exploration only and never become training features. Market comparison is available on the public multi-market build. Local single-market views still show the song statistics.

### Where does a song stand out?

Open **Compare this song across charts** on the [public dashboard](https://modgass.github.io/Spotify-Chart-Duration-Forecast/). The [TypeScript comparison](web/chart-reach.ts) ranks country appearances by the song’s share of all streams reported on that chart. For example, 20 out of 100 streams locally versus 100 out of 1,000 globally gives shares of 20% and 10%, or **2×**. A smaller country can have the higher share despite fewer raw streams.

Comparisons use the same Spotify track ID and the selected chart’s reporting date. Global serves as a benchmark, never as a country. A missing Global appearance leaves the ratio blank. The existing table still shows different reporting dates. Chart share describes the published chart entries and does not measure all Spotify listening. These comparisons are separate from the prediction models.

The CSV export adds `chart_share_pct`, `global_chart_share_pct`, `share_vs_global`, `highest_share_country` and `same_day_countries`. The last two fields cover the loaded country charts on the selected date. Local single-market mode has no cross-market benchmark.

## Follow songs and check predictions

* Pin one song, search for another and compare their forecasts in the same market. Copy a link with both tracks, save a watchlist on this device or export the filtered ranking to CSV.
* Each market starts with daily inputs. After six consecutive earlier charts are available the public dashboard uses the seven-day model. A missing day triggers the daily fallback. An off-chart track has a missing lag, never a fabricated zero. Local on-demand mode uses daily inputs.
* **Forecast checks** compares the previous release against the next chart only for matching dates and markets. It shows up to 14 checks, including returning-song errors, a carry-forward baseline, range coverage, exits and retention Brier score. Checks start with the next chart after deployment. The first saved estimate per chart is frozen for evaluation, including its original inputs, interval and retention score. Later revisions can update the display but cannot overwrite that reference. The selected song shows its previous estimate against the latest reported count when both exist.

The site distinguishes estimates made before, during and after the target date in UTC. These are publication-to-publication comparisons. A delayed source can make a prediction retrospective, even if the next chart was still unavailable. The historical holdout measures a separate forecasting task.
* A failed market keeps its last verified chart and timestamp with a delay warning. A complete outage stops deployment. The workflow reads the previous public JSON before scoring, so its history can be recovered without committing daily chart data.

### Did the forecast beat yesterday's count?

Open **Forecast checks** and select **Before target day** for strictly advance estimates. Switch between daily and seven-day inputs to compare like releases. Each song appearance counts once. Stream error and interval coverage use returning songs, while the Brier score includes exits. The error reduction compares summed absolute error with the prior-count baseline and stays blank when the baseline error is zero.

The reliability chart compares the mean predicted return probability in each 20-point band with the share that returned. Hover a row or use its accessible label to inspect counts and both percentages. Only releases recorded with probability detail appear in this chart. Older checks remain in the summary. These rolling results never feed the models.

## Run the dashboard locally

Use Python 3.11–3.14 with an isolated environment. The trained LightGBM text models are included.

```shell
python -m pip install -e ".[test]"
spotify-live
```

Open the printed loopback URL if your browser does not open automatically. Search by artist, track title, track ID or Spotify link. Switch charts, sort by expected growth and inspect the prediction interval for a song. Run `spotify-live --market gb --snapshot forecast.html` to save an offline view of one market. Stop the local server with Ctrl+C.

The local server fetches chart counts and reported daily changes on demand with a five-minute cache. Missing changes stay missing. The parser requires 200 ranked slots, excludes blank redundant entries with an earlier valid ID, and rejects conflicting duplicates. Feed availability and format can change.

### TypeScript development

The Python package includes the compiled chart module. Its code is inlined into the dashboard so users need no Node installation. To change it, edit `web/chart-reach.ts` and run the following with Node 22+ from the project root.

```sh
npm ci --ignore-scripts
npm test
```

This compiles with strict checking and runs Node’s tests. Commit the updated `src/spotify_forecast/assets/chart-reach.js` with the source. CI checks for build drift before publishing code changes.

### Public deployment

To preview the GitHub Pages build, run the following from the repository root after installation.

```shell
python -m spotify_forecast.publish --output dist
python -m http.server 8000 --bind 127.0.0.1 --directory dist
```

Open http://127.0.0.1:8000/ in a browser. The build produces only `index.html` and `charts.json`. Open pages check for new releases every 15 minutes while visible. For a local replay with the published history, add `--resume` to the build command. Charts more than three days old fail validation. The page flags refresh delays. To retry, run **Publish chart forecasts** from Actions on `main`. GitHub can [pause scheduled workflows after 60 days of repository inactivity](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule). Re-enable the workflow in Actions if needed.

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
4. Train a separate classifier for presence on the next chart. Stream forecasts are conditional on continued chart membership. The separate day-seven models use the same origin-only input definitions. The project does not predict lifetime chart duration or all streams of uncharted songs.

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
