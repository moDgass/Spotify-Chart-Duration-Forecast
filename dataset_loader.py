"""Preview a local chart CSV or compressed CSV without downloading or training."""
from pathlib import Path
import pandas as pd


def load_spotify_data(path=Path("spotify_data/charts_songs_daily.csv"), rows=1000):
    if not 1<=rows<=100000:
        raise ValueError("Choose a preview size between 1 and 100,000")
    return pd.read_csv(path,nrows=rows,usecols=["country","uri","date","streams"])


if __name__=="__main__":
    print(load_spotify_data().head())
