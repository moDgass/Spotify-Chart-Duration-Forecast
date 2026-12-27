"""Build the public dashboard from freshly scored daily charts."""
import argparse
import json
from pathlib import Path
import time

import requests

from .live import CHARTS, forecast, render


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


def build(output: Path):
    charts = {}
    for market in CHARTS:
        data = fetch_market(market)
        # The previous count is a model input only. Publish the chart and predictions.
        for row in data["rows"]:
            row.pop("previous", None)
        charts[market] = data
        print(f"{market}: {len(data['rows'])} tracks, {data['origin']} -> {data['target']}")

    payload = json.dumps(charts, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    html = render(None)
    output.mkdir(parents=True, exist_ok=True)
    (output / "charts.json").write_text(payload, encoding="utf-8")
    (output / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("dist"))
    build(parser.parse_args().output)
