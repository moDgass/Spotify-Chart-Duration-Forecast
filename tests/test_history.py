from datetime import date, timedelta
import json

import pytest
from spotify_forecast import publish
from spotify_forecast.history import advance, matches
from spotify_forecast.live import CHARTS, render
from spotify_forecast.panel import MARKETS


def chart(day, tracks=("a","b")):
    origin = date(2026, 12, day)
    rows = [dict(id=k, streams=day*10+i, prediction=day*10+7, retention=.8, low=0, high=100)
            for i,k in enumerate(tracks)]
    return dict(origin=str(origin), target=str(origin+timedelta(days=1)),
                market="us", rows=rows, checked=str(origin), age=1, model="live")


def test_next_chart_retention_and_stream_errors_are_separate():
    c = matches(chart(1), chart(2,["a","new"]))
    assert (c["n"],c["exits"],c["mae"],c["baseline"]) == (1,1,3,10)
    assert c["brier"] == .34 and c["coverage"] == 1
    assert "mae" not in matches(chart(1),chart(2,["new"]))


def test_history_needs_six_prior_days_and_bounded_checks():
    last = chart(1)
    for i in range(2,18):
        last=advance(chart(i),last)
        assert last["model"] == ("full" if i>=7 else "live")
        assert last["rows"][0]["low"] <= last["rows"][0]["prediction"] <= last["rows"][0]["high"]
    assert len(last["history"]) == 6 and len(last["checks"]) == 14
    again = advance(chart(17),last)
    assert again["checks"] == last["checks"] and again["history"] == last["history"]
    assert "2026-12-17" not in again["history"]


def test_missing_dates_do_not_become_lags():
    prior = chart(1)
    for i in (2,3,4,6,7,8):
        prior = advance(chart(i),prior)
    assert prior["model"] == "live"
    assert "2026-12-06" not in [r["date"] for r in prior["checks"]]
    assert "2026-12-05" not in prior["history"]


def test_reversed_or_unrelated_charts_fail_closed():
    with pytest.raises(ValueError):
        advance(chart(1),chart(2))
    with pytest.raises(ValueError):
        advance(chart(2),dict(chart(1), market="gb"))
    with pytest.raises(ValueError):
        matches(chart(1),chart(3))


def test_carry_only_failed_market(monkeypatch):
    def broken(market):
        raise ValueError("no valid rows")
    monkeypatch.setattr(publish,"fetch_market",broken)
    prior=chart(1)
    fallback=publish.update("us",prior)
    assert fallback["delayed"] and fallback["checked"] == prior["checked"]
    assert "delayed" not in prior
    with pytest.raises(ValueError):
        publish.update("us",None)


def test_markets_follow_model_and_template():
    assert set(CHARTS) <= set(MARKETS)
    assert json.dumps(CHARTS) in render(None)


def test_first_release_is_frozen_and_late_checks_identified():
    initial=advance(dict(chart(1),checked="2026-12-03T01:00:00+00:00"),None)
    revised=chart(1)
    revised["rows"][0]["prediction"]=9999
    day1=advance(revised,initial)
    day2=advance(chart(2),day1)
    assert day2["checks"][0]["mae"] == round(((20-17)+(21-17))/2)
    assert day2["checks"][0]["timing"] == "late"
    assert day2["prior"]["a"] == 17
    assert advance(chart(2),day2)["prior"] == day2["prior"]


def test_first_snapshot_migration_does_not_use_revised_values():
    old=chart(1)
    revised=chart(1)
    revised["rows"][0]["prediction"]=8200
    revised["checked"]="2026-12-02T01:00:00+00:00"
    again=advance(revised,old)
    assert again["first"]["points"]["a"][1] == old["rows"][0]["prediction"]
    next_day=advance(chart(2),again)
    assert next_day["checks"][0]["timing"] == "ahead"

def test_probability_buckets_include_exits_and_first_release_only():
    first = chart(1, ["a", "b", "c"])
    for row, probability in zip(first["rows"], (0, .2, 1)):
        row["retention"] = probability
    saved = advance(first, None)
    revised = advance(chart(1, ["a", "b", "c"]), saved)
    bins = matches(revised, chart(2, ["a", "c"]))["calibration"]
    assert bins[0] == [1, 1, 0] and bins[1] == [1, 0, .2] and bins[4] == [1, 1, 1]


def test_clock_uses_utc_and_invalid_pairs_cannot_be_scored():
    early = dict(chart(1), checked="2026-12-02T00:30:00+02:00")
    assert matches(early, chart(2))["timing"] == "ahead"
    for invalid in (chart(2, ["a", "a"]), chart(2, [])):
        with pytest.raises(ValueError):
            matches(chart(1), invalid)
    with pytest.raises(ValueError):
        matches(dict(chart(1), target="2026-12-03"), chart(3))
