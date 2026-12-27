"""Daily feed statistics stay separate from the stream model and lag store."""
import shutil
import subprocess

import pytest

from spotify_forecast.live import chart_stats, parse_chart, render, stat_number
from test_chart_models import synthetic


def test_feed_metrics_and_delta():
    values = ["8", "+5", "Artist - Track", "137", "2", "(x12)", "252,114", "−1,032",
              "1,099,105", "+3,148", "10,002,345"]
    assert chart_stats(values) == {
        "rank_change":5, "entry":None, "chart_days":137, "peak":2, "times_at_peak":12,
        "stream_change":-1032,"seven_day":1099105,"seven_day_change":3148,
        "chart_total":10002345,
    }


@pytest.mark.parametrize("state, entry", [("RE","reentry"),("NEW","new")])
def test_unknown_previous_day_is_never_zero(state,entry):
    _,rows = parse_chart(synthetic().replace("<td>=</td>",f"<td>{state}</td>",1))
    first = rows[0]
    assert first["entry"] == entry
    assert first["rank_change"] is None
    assert first["stream_change"] is None
    assert first["previous"] is None


def test_missing_statistics_and_zero_are_different():
    row = ["2","=","Song","3","1","","109","0","","—","300"]
    stats=chart_stats(row)
    assert stats["rank_change"]==stats["stream_change"]==0
    assert stats["times_at_peak"] is None
    assert stats["seven_day"] is None and stats["seven_day_change"] is None
    with pytest.raises(ValueError):
        stat_number("1,03")
    with pytest.raises(ValueError):
        stat_number("-100")


def test_extra_stats_preserve_existing_model_inputs():
    _,rows = parse_chart(synthetic(True))
    assert len(rows)==199
    for r in rows:
        assert r["previous"]==12200 and r["streams"]==12345
        assert r["rank_change"]==0 and r["chart_days"]==2


def test_rendered_stats_in_static_and_interactive_modes():
    for payload in (None, {"title":"</script>"}):
        html = render(payload)
        assert 'id="songStats"' in html and 'id="across"' in html
        assert "chart_total" in html and "stream_change" in html
        assert "__LABELS__" not in html and "__PAYLOAD__" not in html
        assert "__CHART_REACH__" not in html and "class ChartIndex" in html
        assert 'id="chartReach"' in html and "global_chart_share_pct" in html
        if shutil.which("node"):
            script = html.split("<script>")[-1].split("</script>")[0]
            subprocess.run(["node","--check"],input=script.encode("utf8"),check=True)
