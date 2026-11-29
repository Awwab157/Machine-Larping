"""Build data/external/stations_geo.csv: lat/lon for every station in station_hour.csv.

CPCB's stations.csv has no coordinates. We geocode with OpenStreetMap Nominatim
(public station names only, generic user-agent, <=1 request/second per its usage policy):
  1. try "<station locality>, <city>, India"
  2. fall back to the city centroid "<city>, <state>, India"
A station match is accepted only if it lies within MAX_KM of the city centroid,
which rejects same-named places elsewhere in India.
Manual overrides can be added to data/external/station_overrides.csv
(StationId,lat,lon) and always take precedence.
"""
import math
import re
from pathlib import Path

import pandas as pd
from geopy.extra.rate_limiter import RateLimiter
from geopy.geocoders import Nominatim

ROOT = Path(__file__).resolve().parents[2]
CPCB = ROOT / "data" / "raw" / "cpcb"
OUT = ROOT / "data" / "external" / "stations_geo.csv"
OVERRIDES = ROOT / "data" / "external" / "station_overrides.csv"
MAX_KM = 40
INDIA_BBOX = (6.0, 37.5, 68.0, 97.5)  # lat_min, lat_max, lon_min, lon_max


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def in_india(lat, lon):
    return INDIA_BBOX[0] <= lat <= INDIA_BBOX[1] and INDIA_BBOX[2] <= lon <= INDIA_BBOX[3]


def locality(station_name: str, city: str) -> list[str]:
    """Candidate query strings from a CPCB station name like 'Anand Vihar, Delhi - DPCC'."""
    name = re.sub(r"\s*-\s*[A-Za-z]+\s*$", "", station_name).strip()  # drop ' - DPCC' agency suffix
    parts = [p.strip() for p in name.split(",") if p.strip() and p.strip().lower() != city.lower()]
    cands = []
    if parts:
        cands.append(", ".join(parts))
        cands.append(parts[-1])  # often the area name, e.g. 'Secretariat, Amaravati' -> 'Secretariat'
        cands.append(parts[0])
    return list(dict.fromkeys(cands))


def main() -> None:
    hourly_ids = pd.read_csv(CPCB / "station_hour.csv", usecols=["StationId"]).StationId.unique()
    st = pd.read_csv(CPCB / "stations.csv")
    st = st[st.StationId.isin(hourly_ids)].reset_index(drop=True)

    geocoder = Nominatim(user_agent="air-quality-course-project", timeout=20)
    geocode = RateLimiter(geocoder.geocode, min_delay_seconds=1.1, max_retries=2, error_wait_seconds=5)

    city_centroids = {}
    for (city, state) in st[["City", "State"]].drop_duplicates().itertuples(index=False):
        loc = geocode(f"{city}, {state}, India") or geocode(f"{city}, India")
        if loc is None:
            raise SystemExit(f"Could not geocode city {city}, {state}")
        city_centroids[city] = (loc.latitude, loc.longitude)
        print(f"city  {city:<20} {loc.latitude:.4f}, {loc.longitude:.4f}")

    rows = []
    for r in st.itertuples(index=False):
        clat, clon = city_centroids[r.City]
        hit = None
        for q in locality(r.StationName, r.City):
            loc = geocode(f"{q}, {r.City}, India")
            if loc and in_india(loc.latitude, loc.longitude):
                d = haversine_km(loc.latitude, loc.longitude, clat, clon)
                if d <= MAX_KM:
                    hit = (loc.latitude, loc.longitude, "station", q)
                    break
        if hit is None:
            hit = (clat, clon, "city_centroid", "")
        lat, lon, src, q = hit
        rows.append(dict(StationId=r.StationId, StationName=r.StationName, City=r.City, State=r.State,
                         lat=round(lat, 5), lon=round(lon, 5), geo_source=src, geo_query=q,
                         km_from_city_centre=round(haversine_km(lat, lon, clat, clon), 1)))
        print(f"{r.StationId:<7} {src:<13} {r.StationName}")

    out = pd.DataFrame(rows)
    if OVERRIDES.exists():
        ov = pd.read_csv(OVERRIDES).set_index("StationId")
        m = out.StationId.isin(ov.index)
        out.loc[m, "lat"] = out.loc[m, "StationId"].map(ov.lat)
        out.loc[m, "lon"] = out.loc[m, "StationId"].map(ov.lon)
        out.loc[m, "geo_source"] = "manual_override"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"\nWrote {OUT} ({len(out)} stations)")
    print(out.geo_source.value_counts().to_string())


if __name__ == "__main__":
    main()
