"""Score only previously published forecasts. Preserve six exact daily lag charts."""
from datetime import date, timedelta

import numpy as np

from .live import score


def matches(old, current):
    """Compare counts only for songs that remain charted. Include exits in retention."""
    if old["market"] != current["market"] or old["target"] != current["origin"]:
        raise ValueError("Charts do not align")
    actual = {r["id"]: r["streams"] for r in current["rows"]}
    pairs = [(r, actual[r["id"]]) for r in old["rows"] if r["id"] in actual]
    n = len(pairs)
    brier = sum((r["retention"] - (r["id"] in actual)) ** 2 for r in old["rows"]) / len(old["rows"])
    result = dict(date=current["origin"], model=old.get("model","live"), n=n,
                  exits=len(old["rows"])-n, brier=round(brier,4), issued=old["checked"])
    if n:
        error = sum(abs(r["prediction"]-y) for r,y in pairs)
        result.update(mae=round(error/n), baseline=round(sum(abs(r["streams"]-y) for r,y in pairs)/n),
                      wape=round(error/sum(y for _,y in pairs),5),
                      coverage=round(sum(r["low"]<=y<=r["high"] for r,y in pairs)/n,4))
    return result


def advance(current, old):
    if not old:
        return current
    if current["market"] != old["market"] or current["origin"] < old["origin"]:
        raise ValueError("Chart regressed or changed market")
    origin = date.fromisoformat(current["origin"])
    dates = [str(origin-timedelta(days=i)) for i in range(1,7)]
    history = dict(old.get("history", {}))
    if old["origin"] < current["origin"]:
        history[old["origin"]] = {r["id"]:r["streams"] for r in old["rows"]}
    current["history"] = {day:history[day] for day in dates if day in history}
    if len(current["history"]) == 6:
        lags = [[r["streams"]] + [history[day].get(r["id"]) for day in dates] for r in current["rows"]]
        score(current,np.array(lags, dtype=float))
    checks = list(old.get("checks", []))
    if old["target"] == current["origin"] and old["origin"] == dates[0]:
        checks = [c for c in checks if c["date"] != current["origin"]]
        checks.append(matches(old,current))
    current["checks"] = checks[-14:]
    return current
