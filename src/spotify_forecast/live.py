"""On-demand chart forecasts. Only chart counts and metadata are retrieved."""
import argparse
from datetime import date,datetime,timedelta,timezone
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler,HTTPServer
import json
from pathlib import Path
import re
import time
from urllib.parse import urlsplit,parse_qs
import webbrowser

import numpy as np
import requests

from . import week
from .panel import ASSETS,MARKETS,inputs
from .learning import load_model, predict, stream_count, bands

CHARTS={
    "global": "Global",
    "gb": "United Kingdom",
    "us": "United States",
    "au": "Australia",
    "br": "Brazil",
    "ca": "Canada",
    "fr": "France",
    "de": "Germany",
    "it": "Italy",
    "jp": "Japan",
    "mx": "Mexico",
    "ng": "Nigeria",
    "ph": "Philippines",
    "za": "South Africa",
    "kr": "South Korea",
    "es": "Spain"
}
FEED="https://kworb.net/spotify/country/{}_daily.html"


class ChartParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows=[]
        self.row=None
        self.cell=None
        self.track=None

    def handle_starttag(self,tag,attrs):
        if tag=="tr":
            self.row=[]
            self.track=None
        elif tag=="td" and self.row is not None:
            self.cell=[]
        elif tag=="a" and self.cell is not None:
            m=re.search(r"/track/([a-zA-Z0-9]{22})\.html",dict(attrs).get("href",""))
            if m:
                self.track=m[1]

    def handle_data(self,data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self,tag):
        if tag=="td" and self.cell is not None:
            self.row.append("".join(self.cell).strip())
            self.cell=None
        if tag=="tr" and self.row is not None:
            if self.track:
                self.rows.append((self.track,self.row))
            self.row=None


def stat_number(cell, *, signed=False):
    """Read an optional feed statistic without converting missing values to zero."""
    value=cell.strip().replace("−","-")
    if value in ("","-","—","N/A"):
        return None
    pattern=r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
    if not re.fullmatch((r"[+-]?" if signed else "")+pattern,value):
        raise ValueError("Invalid chart statistic")
    return int(value.replace(",",""))


def chart_stats(row):
    state=row[1].strip().upper()
    status={"NEW":"new","RE":"reentry"}.get(state)
    move=None if status else (0 if state=="=" else stat_number(state,signed=True))
    match=re.fullmatch(r"\(x([0-9,]+)\)",row[5],flags=re.I)
    return dict(rank_change=move, entry=status, chart_days=stat_number(row[3]),
                peak=stat_number(row[4]), times_at_peak=stat_number(match[1]) if match else None,
                stream_change=None if status else stat_number(row[7],signed=True),
                seven_day=stat_number(row[8]), seven_day_change=stat_number(row[9],signed=True),
                chart_total=stat_number(row[10]))


def parse_chart(html):
    m=re.search(r"Spotify Daily Chart - [^<]+? - (\d{4}/\d{2}/\d{2})",html)
    if not m:
        raise ValueError("Unrecognised chart date")
    origin=datetime.strptime(m[1],"%Y/%m/%d").date()
    parser=ChartParser()
    parser.feed(html)
    records=[]
    if len(parser.rows)!=200:
        raise ValueError("Expected 200 chart slots")
    for index,(track,row) in enumerate(parser.rows,1):
        if len(row)!=11:
            raise ValueError("Unexpected chart columns")
        rank=int(row[0])
        if rank!=index:
            raise ValueError("Invalid rank sequence")
        if not row[6] and not any(row[3:]) and any(r["id"]==track for r in records):
            # Kworb sometimes includes an entirely blank duplicate slot for a track.
            continue
        streams=stat_number(row[6])
        if streams is None:
            raise ValueError("Missing stream count")
        stats=chart_stats(row)
        delta=stats["stream_change"]
        prev=streams-delta if delta is not None else None
        if streams<1 or (prev is not None and prev<0):
            raise ValueError("Invalid chart values")
        records.append(dict(rank=rank,id=track,title=row[2],streams=streams,previous=prev,**stats))
    if len(records)<190 or len({r["id"] for r in records})!=len(records):
        raise ValueError("Conflicting duplicates or insufficient chart coverage")
    return origin,records


def forecast(market):
    if market not in CHARTS:
        raise ValueError("Unsupported live chart")
    url=FEED.format(market)
    response=requests.get(url,timeout=18)
    response.raise_for_status()
    origin,rows=parse_chart(response.content.decode("utf8"))
    target=origin+timedelta(days=1)
    checked=datetime.now(timezone.utc)
    age=(checked.date()-origin).days
    if age<0:
        raise ValueError("Chart is future dated")
    data=dict(origin=str(origin),target=str(target),age=age,market=market,source=url,
              checked=checked.isoformat(timespec="seconds"),
              unusual=origin.month==12 or target.month==12,rows=rows)
    lags=np.array([[r["streams"],r["previous"]] for r in rows],dtype=float)
    return score(data,lags)


def score(data,lags):
    market,rows=data["market"],data["rows"]
    target=date.fromisoformat(data["target"])
    name="full" if lags.shape[1]==7 else "live"
    x=inputs(np.full(len(rows),MARKETS.index(market)),lags,target.weekday())
    model,meta=load_model(name)
    change=predict(model,x)
    point=stream_count(lags[:,0],change)
    lo,hi=bands(x,lags[:,0],change,meta["widths"])
    retention=predict(load_model("retention")[0],x[:,:6])
    for i,r in enumerate(rows):
        r.update(prediction=round(point[i]),low=round(lo[i]),high=round(hi[i]),
                 retention=round(float(retention[i]),4))
    week.apply(data,name,x,lags[:,0])
    data["model"]=name
    return data


def render(data):
    reach = (ASSETS / "chart-reach.js").read_text(encoding="utf8")
    template = (ASSETS / "dashboard.html").read_text(encoding="utf8")
    return template.replace("__CHART_REACH__", reach).replace("__LABELS__",json.dumps(CHARTS)).replace(
        "__PAYLOAD__",json.dumps(data,allow_nan=False).replace("<",r"\u003c"))


class Dashboard(BaseHTTPRequestHandler):
    cache={}

    def do_GET(self):
        if self.headers.get("Host") not in (f"127.0.0.1:{self.server.server_port}",
                                            f"localhost:{self.server.server_port}"):
            self.send_error(400)
            return
        url=urlsplit(self.path)
        if url.path!="/":
            self.send_error(404)
            return
        market=parse_qs(url.query).get("market",["global"])[0]
        if market not in CHARTS:
            self.send_error(400)
            return
        try:
            if market not in self.cache or time.time()-self.cache[market][0]>300:
                self.cache[market]=(time.time(),forecast(market))
            data=render(self.cache[market][1]).encode()
        except (requests.RequestException,ValueError,OSError) as exc:
            print("Chart unavailable",exc)
            self.send_error(502,"Chart unavailable or format changed. Retry later.")
            return
        self.send_response(200)
        self.send_header("Content-Type","text/html; charset=utf-8")
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.end_headers()
        self.wfile.write(data)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--market",choices=CHARTS,default="global")
    p.add_argument("--port",type=int,default=8765)
    p.add_argument("--snapshot",type=Path)
    p.add_argument("--no-browser",action="store_true")
    args=p.parse_args()
    if args.snapshot:
        args.snapshot.parent.mkdir(exist_ok=True,parents=True)
        args.snapshot.write_text(render(forecast(args.market)),encoding="utf8")
        return
    with HTTPServer(("127.0.0.1",args.port),Dashboard) as server:
        url=f"http://127.0.0.1:{server.server_port}/?market={args.market}"
        print(url,flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        server.serve_forever()


if __name__=="__main__":
    main()

