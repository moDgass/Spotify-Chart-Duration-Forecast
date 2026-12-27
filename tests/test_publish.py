import json

import pytest
import requests

from spotify_forecast import publish
from spotify_forecast.live import CHARTS


def chart(market):
    return {
        "market": market,
        "origin": "2026-07-01",
        "target": "2026-07-02",
        "age": 1,
        "rows": [{"previous": 1, "title": "Beyoncé - Example", "prediction": 3}],
    }


def test_publish_all_markets(tmp_path, monkeypatch):
    monkeypatch.setattr(publish, "forecast", chart)
    publish.build(tmp_path)
    assert {f.name for f in tmp_path.iterdir()} == {"index.html", "charts.json"}
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "__PAYLOAD__" not in html and "./charts.json" in html
    assert 'type="application/json">null</script>' in html
    data = json.loads((tmp_path / "charts.json").read_text(encoding="utf-8"))
    assert data.keys() == CHARTS.keys()
    for market, payload in data.items():
        assert payload["market"] == market
        assert payload["rows"] == [{"title": "Beyoncé - Example", "prediction": 3}]


def test_retry_transient_failure(monkeypatch):
    calls = []

    def flaky(market):
        calls.append(market)
        if len(calls) == 1:
            raise requests.Timeout()
        return chart(market)

    monkeypatch.setattr(publish, "forecast", flaky)
    monkeypatch.setattr(publish.time, "sleep", lambda _: None)
    assert publish.fetch_market("gb") == chart("gb")
    assert calls == ["gb", "gb"]


def test_stale_market_does_not_overwrite_good_release(tmp_path, monkeypatch):
    def stale(market):
        return dict(chart(market), age=4 if market == "us" else 1)

    monkeypatch.setattr(publish, "forecast", stale)
    monkeypatch.setattr(publish.time, "sleep", lambda _: None)
    existing = tmp_path / "charts.json"
    existing.write_text("previous release", encoding="utf-8")
    with pytest.raises(ValueError, match="three days"):
        publish.build(tmp_path)
    assert existing.read_text(encoding="utf-8") == "previous release"


def test_invalid_predictions_do_not_publish(tmp_path, monkeypatch):
    monkeypatch.setattr(publish, "forecast", lambda k: dict(chart(k), rows=[{"prediction": float("nan")}]))
    with pytest.raises(ValueError):
        publish.build(tmp_path)
    assert not (tmp_path / "charts.json").exists()
