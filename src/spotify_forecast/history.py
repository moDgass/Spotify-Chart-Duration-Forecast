"""Score only previously published forecasts. Preserve six exact daily lag charts."""
from datetime import date, datetime, timedelta, timezone

import numpy as np

from .live import score


def snapshot(chart):
    """Freeze one prediction per ID from the first build, without duplicating titles."""
    return {
        "issued": chart["checked"], "model": chart.get("model", "live"),
        "points": {r["id"]:[r["streams"],r["prediction"],r["low"],r["high"],r["retention"]]
                   for r in chart["rows"]},
    }


def original(chart):
    """Earlier deployments did not yet carry a frozen snapshot."""
    frozen = chart.get("first")
    if not frozen:
        return chart
    rows = [dict(id=k, streams=v[0], prediction=v[1], low=v[2], high=v[3], retention=v[4])
            for k,v in frozen["points"].items()]
    return dict(chart, checked=frozen["issued"], model=frozen["model"], rows=rows)


def timing(issued, target):
    stamp = datetime.fromisoformat(issued.replace("Z", "+00:00"))
    day = (stamp.astimezone(timezone.utc) if stamp.tzinfo else stamp).date()
    forecast_day = date.fromisoformat(target)
    return "late" if day > forecast_day else "during" if day == forecast_day else "ahead"


def matches(old, current, *, horizon=1):
    """Compare counts only for songs that remain charted. Include exits in retention."""
    if (horizon not in (1, 7) or old["market"] != current["market"] or old["target"] != current["origin"]
            or date.fromisoformat(old["origin"]) + timedelta(days=horizon) != date.fromisoformat(current["origin"])):
        raise ValueError("Charts do not align")
    old = original(old)
    actual = {r["id"]: r["streams"] for r in current["rows"]}
    points = old["rows"]
    if (not points or not actual or len(actual) != len(current["rows"])
            or len({r["id"] for r in points}) != len(points)
            or any(not 0 <= r["retention"] <= 1 for r in points)
            or any(not np.isfinite(y) or y <= 0 for y in actual.values())):
        raise ValueError("Invalid chart for forecast evaluation")
    # Aggregate the first published probability and the outcome, including exits.
    bins = [[0, 0, 0.0] for _ in range(5)]
    for row in points:
        group = bins[min(4, int(row["retention"] * 5))]
        group[0] += 1
        group[1] += int(row["id"] in actual)
        group[2] += row["retention"]
    pairs = [(r, actual[r["id"]]) for r in old["rows"] if r["id"] in actual]
    n = len(pairs)
    brier = sum((r["retention"] - (r["id"] in actual)) ** 2 for r in old["rows"]) / len(old["rows"])
    result = dict(date=current["origin"], model=old.get("model","live"), n=n,
                  exits=len(old["rows"])-n, calibration=bins, brier=round(brier,4), issued=old["checked"],
                  timing=timing(old["checked"],current["origin"]))
    if n:
        error = sum(abs(r["prediction"]-y) for r,y in pairs)
        result.update(mae=round(error/n), baseline=round(sum(abs(r["streams"]-y) for r,y in pairs)/n),
                      wape=round(error/sum(y for _,y in pairs),5),
                      coverage=round(sum(r["low"]<=y<=r["high"] for r,y in pairs)/n,4))
    return result


def advance_week(current, old):
    """Freeze day-seven issues by exact target. A skipped chart never substitutes for one."""
    if "week_target" not in current:
        return current
    now, target = current["origin"], current["week_target"]
    if date.fromisoformat(target) != date.fromisoformat(now) + timedelta(days=7):
        raise ValueError("Unexpected day-seven target")
    old = old or {}
    queue = {k: v for k, v in old.get("week_pending", {}).items() if now <= k <= target}
    checks = list(old.get("week_checks", []))
    if now in queue:
        issued = queue.pop(now)
        prior = dict(origin=issued["origin"], target=now, market=issued["market"], first=issued)
        checks.append(matches(prior, current, horizon=7))
        current["week_prior"] = {r["id"]:issued["points"][r["id"]][1]
                                 for r in current["rows"] if r["id"] in issued["points"]}
    elif old.get("origin") == now and "week_prior" in old:
        current["week_prior"] = old["week_prior"]
    if target not in queue:
        queue[target] = dict(origin=now, market=current["market"], issued=current["checked"],
            model=current["model"], points={
                r["id"]: [r["streams"], r["week_prediction"], r["week_low"], r["week_high"],
                          r["week_presence"]] for r in current["rows"]})
    current.update(week_pending=queue, week_checks=checks[-14:])
    return current


def advance(current, old):
    if not old:
        current["first"] = snapshot(current)
        return advance_week(current, old)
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
        prior = original(old)
        predictions = {r["id"]:r["prediction"] for r in prior["rows"]}
        current["prior"] = {r["id"]:predictions[r["id"]] for r in current["rows"] if r["id"] in predictions}
    if old["origin"] == current["origin"]:
        current["first"] = old.get("first") or snapshot(old)
        if "prior" in old:
            current["prior"] = old["prior"]
    else:
        current["first"] = snapshot(current)
    current["checks"] = checks[-14:]
    return advance_week(current, old)
