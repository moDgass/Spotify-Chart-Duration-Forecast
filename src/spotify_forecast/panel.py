"""Exact calendar lags from the existing local profile. No target-side features."""
from collections import deque,Counter
from contextlib import closing
from datetime import date,timedelta
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
ASSETS=Path(__file__).parent/"assets"
PLAN=json.loads((ASSETS/"dates.json").read_text())
MARKETS=PLAN["market_scope"]
START=date.fromisoformat(PLAN["development_periods"][0]["start"])
CUTOFF=date.fromisoformat(PLAN["final_holdout"]["start"])
END=date.fromisoformat(PLAN["final_holdout"]["end"])
CACHE=ROOT/"artifacts"/"panel"
LIVE=["market","target_weekday","log_origin","log_change","market_change","relative_position"]
FULL=LIVE+["lag3_delta","lag4_delta","lag5_delta","lag6_delta","lag7_delta","days_seen","spread"]


def valid_count(n,valid,lo,hi):
    if n<1 or n!=valid or lo is None or lo!=hi or lo<0 or not np.isfinite(lo):
        raise ValueError("Invalid or conflicting observations")
    return lo


def inputs(market,lags,weekday):
    """Only lag 1 and lag 2 are required by the live path. Lag 1 is the origin."""
    log=np.log1p(lags)
    change=log[:,0]-log[:,1]
    central=pd.Series(change).groupby(market).transform("median").to_numpy()
    rank=pd.Series(lags[:,0]).groupby(market).rank(pct=True).to_numpy()
    x=np.column_stack([market,np.full(len(market),weekday),log[:,0],change,central,rank])
    if lags.shape[1]==7:
        x=np.column_stack([x,log[:,2:]-log[:,[0]],np.isfinite(log).sum(axis=1),np.nanstd(log,axis=1)])
    return x


def at_origin(history,weekday):
    prev=list(reversed(history))
    keys=list(prev[0])
    lags=np.array([[chart.get(k,np.nan) for chart in prev] for k in keys],dtype=float)
    markets=np.array([k[0] for k in keys])
    return keys,inputs(markets,lags,weekday),lags[:,0],lags[:,6]


def verified_profile(profile):
    """Reject archives outside the reviewed source and duplicate policy."""
    meta=json.loads(profile.read_text())
    if (not meta["complete_scan"] or meta["source"]["sha256"]!=PLAN["profile_sha256"]
        or meta["duplicates"]["groups_with_conflicting_valid_streams"] or
        any(v for k,v in meta["benchmark_blockers"].items() if k!="duplicate_extra_rows")):
        raise ValueError("Expected the frozen source profile without conflicts")


def extract(profile,holdout=False):
    """Use one validated stream value per key. Count all redundant copies."""
    verified_profile(profile)
    market_ids={v:i for i,v in enumerate(MARKETS)}
    start,end=(CUTOFF,END) if holdout else (START,CUTOFF-timedelta(days=1))
    history=deque(maxlen=7)
    extras=Counter()
    CACHE.mkdir(exist_ok=True,parents=True)
    with closing(sqlite3.connect(profile.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)) as con:
        con.execute("PRAGMA cache_size=-65536")
        for offset in range(-7,(end-start).days+1):
            t=start+timedelta(days=offset)
            current={}
            for country,uri,n,v,lo,hi in con.execute(
                    "SELECT country,uri,key_rows,valid_stream_rows,min_streams,max_streams "
                    "FROM observation_keys WHERE date=? ORDER BY country",(t.isoformat(),)):
                if country in market_ids:
                    current[market_ids[country],uri]=valid_count(n,v,lo,hi)
                    if n>1:
                        extras[t.isoformat()+"/"+country]+=n-1
            if len({m for m,_ in current})!=len(MARKETS):
                raise ValueError(f"Missing market at {t}")
            if offset>=0:
                keys,x,origin,weekly=at_origin(history,t.weekday())
                labels=np.array([current.get(k,np.nan) for k in keys])
                np.save(CACHE/f"{t}.npy",np.column_stack([origin,weekly,labels,x]).astype(np.float32))
            history.append(current)
            if offset%15==0:
                print("Extracted through",t,flush=True)
    (CACHE/f"extras-{start}.json").write_text(json.dumps(extras))


def period(start,end):
    return np.concatenate([np.load(CACHE/f"{start+timedelta(days=i)}.npy",allow_pickle=False)
                           for i in range((end-start).days+1)])


if __name__=="__main__":
    profile=next((ROOT/"artifacts/stage2/profile").glob("profile-*-full.json"))
    extract(profile)

