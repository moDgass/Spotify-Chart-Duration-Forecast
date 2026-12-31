"""Direct day-seven forecasts. Fit and calibrate with labels known before each origin."""
from collections import deque
from contextlib import closing
from datetime import date, timedelta
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import lightgbm as lgb
import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

from .learning import TRAIN_END, REPORT, metrics, predict, stream_count, band_groups, bands
from .panel import (ASSETS, CUTOFF, END, FULL, LIVE, MARKETS, START, at_origin,
                    valid_count, verified_profile)

STEP = timedelta(days=7)
DAY = timedelta(days=1)
TRAIN = (START + STEP - DAY, TRAIN_END)
CALIBRATE = (TRAIN_END + STEP + DAY, CUTOFF - STEP - DAY)
TEST = (CUTOFF, END)
MODES = {"live": LIVE, "full": FULL}


def example(charts):
    """Read origin minus six through origin, skip six days, then match the outcome."""
    if len(charts) != 14 or any(b[0] - a[0] != DAY for a, b in zip(charts, charts[1:])):
        raise ValueError("Need fourteen consecutive market snapshots")
    target, actual = charts[-1]
    keys, x, origin, _ = at_origin([v for _, v in charts[:7]], target.weekday())
    y = [actual.get(k, np.nan) for k in keys]
    return np.column_stack([origin, y, x])


def panel(profile, period):
    verified_profile(profile)
    start, end = period
    ids = {m: i for i, m in enumerate(MARKETS)}
    window = deque(maxlen=14)
    batches = []
    query = """SELECT country,uri,key_rows,valid_stream_rows,min_streams,max_streams
               FROM observation_keys WHERE date=? ORDER BY country"""
    with closing(sqlite3.connect(profile.resolve().with_suffix(".sqlite").as_uri()+"?mode=ro", uri=True)) as db:
        for i in range(-13, (end-start).days+1):
            day = start + i*DAY
            values = {(ids[m], uri): valid_count(*counts)
                      for m, uri, *counts in db.execute(query, (day.isoformat(),)) if m in ids}
            if len({m for m, _ in values}) != len(ids):
                raise ValueError(f"Missing chart on {day}")
            window.append((day, values))
            if i >= 0:
                batches.append(example(list(window)))
    return np.vstack(batches)


def fit(x, origin, y, columns, binary):
    seen = np.isfinite(y)
    if binary:
        labels = seen.astype(int)
    else:
        x = x[seen]
        labels = np.log1p(y[seen]) - np.log1p(origin[seen])
    dataset = lgb.Dataset(x, label=labels, categorical_feature=[0, 1], feature_name=columns)
    params = dict(objective="binary" if binary else "regression_l1", num_leaves=31,
                  learning_rate=.08, min_data_in_leaf=150, lambda_l2=8, verbosity=-1,
                  deterministic=True, force_col_wise=True, seed=42, num_threads=3, max_bin=127)
    return lgb.train(params, dataset, num_boost_round=90 if binary else 140)


def train(profile):
    if not TRAIN[1] < CALIBRATE[0]-STEP or not CALIBRATE[1] < TEST[0]-STEP:
        raise ValueError("Forecast origin must follow all labels used for fitting")
    train = panel(profile, TRAIN)
    cal = panel(profile, CALIBRATE)
    cal = cal[np.isfinite(cal[:, 1])]
    info = dict(horizon=7, training=list(map(str, TRAIN)), calibration=list(map(str, CALIBRATE)),
                candidates=len(train), calibrated=len(cal), models={})
    for name, columns in MODES.items():
        end = 2 + len(columns)
        spec = {}
        for kind in ("count", "presence"):
            model = fit(train[:, 2:end], train[:, 0], train[:, 1], columns, kind == "presence")
            path = ASSETS / f"week-{name}-{kind}.txt"
            model.save_model(str(path))
            spec[kind] = sha256(path.read_bytes()).hexdigest()
            if kind == "count":
                x = cal[:, 2:end]
                errors = np.abs(np.log1p(cal[:, 1]) - np.log1p(cal[:, 0]) - predict(model, x))
                spec["widths"] = [float(np.quantile(errors[band_groups(x)==i], .9, method="higher"))
                                  for i in range(4)]
        info["models"][name] = spec
        print("Fitted", name, flush=True)
    (ASSETS / "week.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")
    load.cache_clear()


@lru_cache(maxsize=2)
def load(name):
    meta = json.loads((ASSETS / "week.json").read_text())
    if meta["horizon"] != 7:
        raise ValueError("Unexpected forecast horizon")
    spec = meta["models"][name]
    models = []
    for kind in ("count", "presence"):
        path = ASSETS / f"week-{name}-{kind}.txt"
        if sha256(path.read_bytes()).hexdigest() != spec[kind]:
            raise ValueError("Day-seven model checksum changed")
        model = lgb.Booster(model_file=str(path))
        if model.feature_name() != MODES[name]:
            raise ValueError("Day-seven feature mismatch")
        models.append(model)
    return (*models, spec["widths"])


def estimates(name, x, origin):
    regressor, classifier, widths = load(name)
    change = predict(regressor, x)
    low, high = bands(x, origin, change, widths)
    return stream_count(origin, change), low, high, predict(classifier, x)


def apply(chart, name, x, origin):
    target = date.fromisoformat(chart["origin"]) + STEP
    inputs = x.copy()
    inputs[:, 1] = target.weekday()
    values = estimates(name, inputs, origin)
    chart["week_target"] = target.isoformat()
    for row, (point, low, high, presence) in zip(chart["rows"], zip(*values), strict=True):
        row.update(week_prediction=round(point), week_low=round(low), week_high=round(high),
                   week_presence=round(float(presence), 4))


def evaluate(profile):
    test = panel(profile, TEST)
    seen = np.isfinite(test[:, 1])
    origin, y = test[seen, 0], test[seen, 1]
    report = dict(targets=list(map(str, TEST)), horizon=7, markets=len(MARKETS), candidates=len(test),
                  observed=len(y), persistence=metrics(y, origin))
    for name, columns in MODES.items():
        x = test[:, 2:2+len(columns)]
        point, low, high, p = estimates(name, x, test[:, 0])
        mae = np.abs(point[seen] - y)
        base = np.abs(origin-y)
        markets = x[seen, 0]
        wins = sum(int(mae[markets==i].sum() < base[markets==i].sum()) for i in range(len(MARKETS)))
        report[name] = dict(metrics=metrics(y, point[seen]), reduction=float(1-mae.sum()/base.sum()),
                            markets_won=wins, coverage_90=float(((low[seen]<=y)&(y<=high[seen])).mean()),
                            presence_auc=float(roc_auc_score(seen, p)),
                            presence_brier=float(brier_score_loss(seen, p)))
    REPORT.mkdir(exist_ok=True)
    output = json.dumps(report, indent=2, allow_nan=False)
    (REPORT/"day-seven.json").write_text(output+"\n")
    print(output)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    (evaluate if args.evaluate else train)(args.profile)
