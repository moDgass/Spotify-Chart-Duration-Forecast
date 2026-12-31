"""Build the public dashboard from freshly scored daily charts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
import json
from pathlib import Path
import time

import requests

from .live import CHARTS, forecast, render
from .history import advance


def fetch_market(market):
    """Retry transient failures, but never publish a partial chart."""
    for attempt in range(3):
        try:
            data = forecast(market)
            if data["age"] > 3:
                raise ValueError(f"{market} chart is over three days old")
            return data
        except (requests.RequestException, ValueError) as exc:
            if attempt == 2:
                raise
            print(f"Retrying {market} after {type(exc).__name__}", flush=True)
            time.sleep(5 * (attempt + 1))


SITE = "https://modgass.github.io/Spotify-Chart-Duration-Forecast/charts.json"


def last_release():
    response = requests.get(SITE, headers={"Cache-Control":"no-cache"}, timeout=30)
    response.raise_for_status()
    result = response.json()
    if not isinstance(result,dict) or "global" not in result:
        raise ValueError("Invalid previous deployment")
    for market, chart in result.items():
        if chart["market"] != market or len(chart["rows"]) < 190:
            raise ValueError("Invalid previous chart")
    return result


def update(market, old):
    try:
        chart = fetch_market(market)
        if old or "week_target" in chart:
            chart = advance(chart,old)
        for row in chart["rows"]:
            row.pop("previous",None)
        return chart
    except (requests.RequestException, ValueError):
        if not old:
            raise
        age = (datetime.now(timezone.utc).date() - date.fromisoformat(old["origin"])).days
        print(f"Retaining last verified {market} chart, {age} days old")
        return dict(old, age=age, delayed=True)


def build(output: Path, previous=None):
    charts = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {m:pool.submit(update,m,(previous or {}).get(m)) for m in CHARTS}
        for market,future in futures.items():
            data = future.result()
            charts[market] = data
            print(f"{market}: {len(data['rows'])} tracks, {data['origin']} -> {data['target']}")
    if all(c.get("delayed") for c in charts.values()):
        raise ValueError("No charts could be refreshed")
    payload = json.dumps(charts, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    html = render(None)
    output.mkdir(parents=True, exist_ok=True)
    (output / "charts.json").write_text(payload, encoding="utf-8")
    (output / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("dist"))
    parser.add_argument("--resume", action="store_true", help="Carry history from the last public deployment")
    args = parser.parse_args()
    build(args.output, last_release() if args.resume else None)
