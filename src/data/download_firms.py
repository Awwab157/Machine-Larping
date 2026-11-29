"""Download NASA FIRMS MODIS (Collection 6.1) active-fire detections for India, 2014-2020.

Source: NASA Fire Information for Resource Management System (FIRMS),
https://firms.modaps.eosdis.nasa.gov/country/ - yearly country CSVs, no login required.
NASA data are openly shared without restriction; cite FIRMS / MODIS C6.1 (MCD14).
2014 is included so that fire features for early January 2015 have history.
"""
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "raw" / "firms"
URL = "https://firms.modaps.eosdis.nasa.gov/data/country/modis/{y}/modis_{y}_India.csv"
YEARS = range(2014, 2021)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for y in YEARS:
        f = OUT / f"modis_{y}_India.csv"
        if not f.exists():
            r = requests.get(URL.format(y=y), timeout=300)
            r.raise_for_status()
            f.write_bytes(r.content)
        df = pd.read_csv(f)
        print(f"{y}: {len(df):>7} detections, {df.acq_date.min()} .. {df.acq_date.max()}")
    print("columns:", list(df.columns))


if __name__ == "__main__":
    main()
