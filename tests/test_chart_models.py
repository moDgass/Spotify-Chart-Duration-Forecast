import json
import numpy as np
import pytest
from spotify_forecast.learning import load_model, predict, stream_count, bands, REPORT
from spotify_forecast.live import parse_chart,render
from spotify_forecast.panel import at_origin, valid_count, LIVE, FULL, MARKETS, ASSETS


def synthetic(extra=False):
    rows=[]
    for i in range(1,201):
        track=1 if i==200 and extra else i
        song=f'<a href="../track/{track:022d}.html">Song</a>'
        cells=[i,"=",song,2,1,"","12,345","+145",1,0,1]
        if extra and i==200:
            cells=[i,"",song]+[""]*8
        rows.append("<tr>"+"".join(f"<td>{v}</td>" for v in cells)+"</tr>")
    return "Spotify Daily Chart - Global - 2026/01/12"+"".join(rows)


def test_chart_parser_and_duplicate_slot():
    d,rows=parse_chart(synthetic(True))
    assert len(rows)==199 and str(d)=="2026-01-12"
    assert rows[0]["previous"]==12200
    with pytest.raises(ValueError):
        parse_chart(synthetic().replace("2026/01/12","?"))
    with pytest.raises(ValueError):
        parse_chart(synthetic().replace("0000000000000000000002","0000000000000000000001"))


def test_calendar_gaps_and_origin():
    key=(0,"track")
    history=[{key:10},{},{},{},{},{key:16},{key:20}]
    keys,x,last,week=at_origin(history,1)
    assert keys==[key] and last[0]==20 and week[0]==10
    assert np.isnan(x[0,6]) and x.shape==(1,len(FULL))
    assert x[0,3]==pytest.approx(np.log(21/17))
    assert x[0,-2]==3


def test_live_model_reload_and_bounds():
    x=np.array([[1,2,10,.04,.03,.9],[1,2,9,np.nan,.03,.1]])
    model,meta=load_model("live")
    response=predict(model,x)
    origin=np.array([22025.,8102.])
    lower,upper=bands(x,origin,response,meta["widths"])
    predicted=stream_count(origin,response)
    assert (lower<=predicted).all() and (upper>=predicted).all()
    assert model.num_feature()==len(LIVE)
    assert load_model("full")[0].num_feature()==len(FULL)
    odds=predict(load_model("retention")[0],x)
    assert ((odds>=0)&(odds<=1)).all()


def test_duplicate_rules():
    assert valid_count(2,2,31,31)==31
    with pytest.raises(ValueError):
        valid_count(2,2,30,31)


def test_holdout():
    r=json.loads((REPORT/"holdout.json").read_text())
    meta=json.loads((ASSETS/"models.json").read_text())
    assert meta["train_end"]<meta["selection_end"]<meta["calibration_end"]<r["start"]
    assert r["candidates"]>r["observed"]==r["live"]["metrics"]["n"]==r["full"]["metrics"]["n"]
    assert len(MARKETS)==len(r["live"]["markets"])==71


def test_encoded_snapshot():
    html=render({"title":"</script><script>injected()"})
    assert "<script>injected()" not in html
