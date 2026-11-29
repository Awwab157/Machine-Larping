"""Download hourly ERA5 reanalysis weather for every station's grid cell via Open-Meteo.

Source: ECMWF ERA5 (Copernicus Climate Change Service), served by the Open-Meteo
Historical Weather API (https://open-meteo.com/en/docs/historical-weather-api), CC BY 4.0.

Stations are mapped to their nearest 0.25 deg ERA5 cell; each unique cell is fetched once,
one calendar year per request, timestamps in UTC. Output:
  data/raw/era5/<cell_id>/<year>.parquet
  data/raw/era5/station_cells.csv   (StationId -> cell_id, cell lat/lon)
Resumable: existing year files are skipped. Paced to stay under the free-tier limits
(5,000 weighted calls/hour, 10,000/day); waits and retries on HTTP 429.
"""
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
GEO = ROOT / "data" / "external" / "stations_geo.csv"
OUT = ROOT / "data" / "raw" / "era5"
URL = "https://archive-api.open-meteo.com/v1/archive"
VARS = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m", "surface_pressure",
    "precipitation", "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m",
    "cloud_cover", "shortwave_radiation", "boundary_layer_height", "et0_fao_evapotranspiration",
]
# A few days of margin on both sides for lag features and the IST<->UTC shift.
YEARS = {2014: ("2014-12-20", "2014-12-31"), 2015: None, 2016: None, 2017: None,
         2018: None, 2019: None, 2020: ("2020-01-01", "2020-07-05")}
PAUSE_S = 20          # ~31 weighted calls per full-year request -> ~5,500/h worst case is avoided by retries
RATE_LIMIT_WAIT_S = 600


def cell_of(lat: float, lon: float) -> tuple[float, float]:
    return round(lat / 0.25) * 0.25, round(lon / 0.25) * 0.25


def fetch(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    params = dict(latitude=lat, longitude=lon, start_date=start, end_date=end,
                  hourly=",".join(VARS), models="era5", timezone="GMT")
    attempt = 0
    while attempt < 8:
        r = requests.get(URL, params=params, timeout=120)
        if r.status_code == 429 and "Daily" in r.text:
            # Daily quota used up: sleep until shortly after the next UTC midnight, then carry on.
            now = datetime.now(timezone.utc)
            reset = (now + timedelta(days=1)).replace(hour=0, minute=10, second=0, microsecond=0)
            wait = (reset - now).total_seconds()
            print(f"  daily limit reached at {now:%H:%M} UTC; sleeping {wait / 3600:.1f} h until "
                  f"{reset:%Y-%m-%d %H:%M} UTC ({(reset + timedelta(hours=5, minutes=30)):%H:%M} IST)", flush=True)
            time.sleep(wait)
            continue  # quota waits do not count as failed attempts
        if r.status_code == 429:
            print(f"  rate-limited, waiting {RATE_LIMIT_WAIT_S}s ({r.text[:120]})", flush=True)
            time.sleep(RATE_LIMIT_WAIT_S)
            continue
        attempt += 1
        if r.status_code >= 500:
            time.sleep(30 * attempt)
            continue
        if r.status_code >= 500:
            time.sleep(30 * (attempt + 1))
            continue
        r.raise_for_status()
        h = r.json()["hourly"]
        df = pd.DataFrame(h)
        df["time"] = pd.to_datetime(df["time"])  # UTC
        return df.rename(columns={"time": "datetime_utc"})
    raise RuntimeError(f"giving up on {lat},{lon} {start}..{end}")


def main() -> None:
    geo = pd.read_csv(GEO)
    cells = geo.apply(lambda r: cell_of(r.lat, r.lon), axis=1)
    geo["cell_lat"] = [c[0] for c in cells]
    geo["cell_lon"] = [c[1] for c in cells]
    geo["cell_id"] = [f"{a:.2f}_{b:.2f}" for a, b in cells]
    OUT.mkdir(parents=True, exist_ok=True)
    geo[["StationId", "City", "lat", "lon", "cell_id", "cell_lat", "cell_lon"]].to_csv(OUT / "station_cells.csv", index=False)

    todo = geo.drop_duplicates("cell_id")[["cell_id", "cell_lat", "cell_lon"]].itertuples(index=False)
    todo = list(todo)
    print(f"{len(todo)} cells x {len(YEARS)} years", flush=True)
    for i, (cid, clat, clon) in enumerate(todo, 1):
        d = OUT / cid
        d.mkdir(exist_ok=True)
        for year, rng in YEARS.items():
            f = d / f"{year}.parquet"
            if f.exists():
                continue
            start, end = rng or (f"{year}-01-01", f"{year}-12-31")
            df = fetch(clat, clon, start, end)
            df.to_parquet(f, index=False)
            print(f"[{i}/{len(todo)}] {cid} {year}: {len(df)} rows", flush=True)
            time.sleep(PAUSE_S)
    print("ERA5 download complete.", flush=True)


if __name__ == "__main__":
    main()
