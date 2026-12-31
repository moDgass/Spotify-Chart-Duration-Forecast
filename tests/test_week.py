from datetime import date, timedelta
import json

import numpy as np
import pytest

from spotify_forecast import week
from spotify_forecast.history import advance, matches
from spotify_forecast.live import score


def test_windows_are_purged_and_targets_are_not_features():
    assert week.TRAIN[1] < week.CALIBRATE[0] - week.STEP
    assert week.CALIBRATE[1] < week.TEST[0] - week.STEP
    snapshots = [(date(2026, 1, day), {(0,"a"):day, (0,"b"):100}) for day in range(1, 15)]
    before = week.example(snapshots)
    for _, values in snapshots[7:]:
        values.clear()
        values[0, "a"] = 9999
    after = week.example(snapshots)
    np.testing.assert_array_equal(before[:, 2:], after[:, 2:])
    assert after[0, 0] == 7 and after[0, 1] == 9999 and np.isnan(after[1, 1])
    assert after[0, 3] == snapshots[-1][0].weekday()
    with pytest.raises(ValueError):
        week.example(snapshots[1:])


def daily(day, count=100, ids=("a", "b")):
    origin = date(2026, 12, day)
    chart = dict(origin=str(origin), target=str(origin+timedelta(days=1)), checked=str(origin),
                 market="gb", rows=[dict(id=k, streams=count) for k in ids])
    return score(chart, np.full((len(ids), 2), count, dtype=float))


def test_week_freeze_alignment_exits_and_duplicate_releases():
    initial = advance(daily(1), None)
    issued = initial["rows"][0]["week_prediction"]
    updated = advance(daily(1, 10000), initial)
    assert updated["week_pending"] == initial["week_pending"]
    for day in range(2, 8):
        updated = advance(daily(day), updated)
    assert not updated["week_checks"] and len(updated["week_pending"]) == 7
    checked = advance(daily(8, 125, ("a","c")), updated)
    check, = checked["week_checks"]
    assert check["mae"] == abs(issued-125) and check["baseline"] == 25
    assert check["n"] == check["exits"] == 1
    assert checked["week_prior"] == {"a":issued}
    assert advance(daily(8), checked)["week_checks"] == [check]
    assert len(checked["week_pending"]) == 7
    assert not advance(daily(9), initial)["week_checks"]
    with pytest.raises(ValueError):
        matches(initial, daily(2), horizon=7)


def test_weekday_and_modes(monkeypatch):
    for size in (2, 7):
        d = daily(30)
        inputs = []
        real = week.estimates
        def collect(name, x, origin):
            inputs.append(x.copy())
            return real(name, x, origin)
        with monkeypatch.context() as patch:
            patch.setattr(week, "estimates", collect)
            score(d, np.full((2, size), 100, dtype=float))
        assert d["week_target"] == "2027-01-06"
        assert inputs[0][0, 1] == date(2027, 1, 6).weekday()
        assert inputs[0].shape == (2, len(week.MODES[d["model"]]))
        for r in d["rows"]:
            assert 0 <= r["week_low"] <= r["week_prediction"] <= r["week_high"]
            assert 0 <= r["week_presence"] <= 1
        json.dumps(d, allow_nan=False)

def test_fresh_deployment_starts_queue(monkeypatch):
    from spotify_forecast import publish
    monkeypatch.setattr(publish, "fetch_market", lambda market: daily(1))
    issue = publish.update("gb", None)
    assert "2026-12-08" in issue["week_pending"]
    assert issue["first"]["issued"] == issue["checked"]
