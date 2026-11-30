"""Weather and upwind-fire features for every row of features_noweather.parquet (D6).

Strict features (used by the main models), known at forecast time t:
  - the 13 ERA5 variables at the latest ERA5 hour <= t (CPCB hours sit at :30 UTC, so this is t - 30 min).
    Wind direction is encoded as u/v components.
  - over the past 24 ERA5 hours (<= t): mean boundary-layer height, total rain, mean wind speed,
    and the 24 h temperature change
  - fire_upwind300_24h: fires within 300 km in (t-27h, t-3h], each weighted by how directly the
    station-cell wind at the fire hour blows from the fire towards the station (cos of the angle, >= 0)
Ablation only ("perfect weather forecast", prefix fc_), NOT known at t:
  - the 13 variables at the target time t+24 h (mean of the two neighbouring ERA5 hours)
  - over the hours in (t, t+24]: mean BLH, total rain, mean wind speed

Output: data/processed/features_weather.parquet (same row order as features_noweather.parquet).
Kept as a separate file so that neither table has to be loaded whole on a low-RAM machine.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW, EXT, OUT = ROOT / "data" / "raw", ROOT / "data" / "external", ROOT / "data" / "processed"
F32 = np.float32
SHORT = {"temperature_2m": "temp", "relative_humidity_2m": "rh", "dew_point_2m": "dewpt", "surface_pressure": "pres",
         "precipitation": "rain", "wind_speed_10m": "wspd", "wind_gusts_10m": "gust", "cloud_cover": "cloud",
         "shortwave_radiation": "swrad", "boundary_layer_height": "blh", "et0_fao_evapotranspiration": "et0"}


def load_cell(cell_id: str) -> pd.DataFrame:
    w = pd.concat(pd.read_parquet(p) for p in sorted((RAW / "era5" / cell_id).glob("*.parquet")))
    w = w.drop_duplicates("datetime_utc").set_index("datetime_utc").sort_index()
    w.index = w.index.astype("datetime64[us]")
    rad = np.deg2rad(w["wind_direction_10m"])
    w["u"], w["v"] = -w["wind_speed_10m"] * np.sin(rad), -w["wind_speed_10m"] * np.cos(rad)  # wind vector (towards)
    w = w.rename(columns=SHORT)
    full = pd.date_range(w.index.min(), w.index.max(), freq="h").astype("datetime64[us]")
    return w.reindex(full)


WCOLS = list(SHORT.values()) + ["u", "v"]


def bearing_deg(lat1, lon1, lat2, lon2):
    """Initial bearing from point 1 to point 2, degrees clockwise from north (inputs in radians)."""
    dl = lon2 - lon1
    y = np.sin(dl) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dl)
    return (np.degrees(np.arctan2(y, x)) + 360) % 360


def main() -> None:
    keys = pd.read_parquet(OUT / "features_noweather.parquet", columns=["StationId", "Datetime"])
    cells = pd.read_csv(RAW / "era5" / "station_cells.csv").set_index("StationId")
    geo = pd.read_csv(EXT / "stations_geo.csv").set_index("StationId")

    fires = pd.concat(pd.read_csv(p, usecols=["latitude", "longitude", "acq_date", "acq_time", "confidence"])
                      for p in sorted((RAW / "firms").glob("modis_*_India.csv")))
    fires = fires[fires.confidence >= 30]
    hhmm = fires.acq_time.astype(int)
    fires["hr"] = (pd.to_datetime(fires.acq_date) + pd.to_timedelta(hhmm // 100, "h")).astype("datetime64[us]")
    flat, flon = np.radians(fires.latitude.to_numpy()), np.radians(fires.longitude.to_numpy())

    names = ([f"w_{c}" for c in WCOLS] + ["w_blh_mean24", "w_rain_sum24", "w_wspd_mean24", "w_temp_chg24", "fire_upwind300_24h"]
             + [f"fc_{c}" for c in WCOLS] + ["fc_blh_mean_next24", "fc_rain_sum_next24", "fc_wspd_mean_next24"])
    out = {n: np.full(len(keys), np.nan, dtype=F32) for n in names}

    cache = {}
    for sid, idx in keys.groupby("StationId").indices.items():
        cid = cells.at[sid, "cell_id"]
        if cid not in cache:
            cache = {cid: load_cell(cid)}  # keep one cell in memory at a time (stations are grouped by id, cells repeat)
        w = cache[cid]
        t_utc = (keys.Datetime.iloc[idx] - pd.Timedelta(hours=5, minutes=30)).to_numpy().astype("datetime64[us]")
        f = pd.DatetimeIndex(t_utc).floor("h")             # latest ERA5 hour <= t
        f_next = f + pd.Timedelta("1h")

        # strict: values at f
        at_f = w.reindex(f)
        for c in WCOLS:
            out[f"w_{c}"][idx] = at_f[c].to_numpy()
        past = pd.DataFrame({"blh": w.blh.rolling(24, min_periods=18).mean(), "rain": w.rain.rolling(24, min_periods=18).sum(),
                             "wspd": w.wspd.rolling(24, min_periods=18).mean(), "tchg": w.temp - w.temp.shift(24)}).reindex(f)
        out["w_blh_mean24"][idx], out["w_rain_sum24"][idx] = past.blh.to_numpy(), past.rain.to_numpy()
        out["w_wspd_mean24"][idx], out["w_temp_chg24"][idx] = past.wspd.to_numpy(), past.tchg.to_numpy()

        # ablation: weather at the target time and over (t, t+24]
        a, b = w.reindex(f + pd.Timedelta("24h")), w.reindex(f_next + pd.Timedelta("24h"))
        for c in WCOLS:
            out[f"fc_{c}"][idx] = 0.5 * (a[c].to_numpy() + b[c].to_numpy())
        nxt = pd.DataFrame({"blh": w.blh.rolling(24, min_periods=18).mean(), "rain": w.rain.rolling(24, min_periods=18).sum(),
                            "wspd": w.wspd.rolling(24, min_periods=18).mean()}).reindex(f + pd.Timedelta("24h"))  # window ending f+24 = hours (f, f+24]
        out["fc_blh_mean_next24"][idx], out["fc_rain_sum_next24"][idx] = nxt.blh.to_numpy(), nxt.rain.to_numpy()
        out["fc_wspd_mean_next24"][idx] = nxt.wspd.to_numpy()

        # upwind-weighted fire count: same window as the other fire features, (t-27h, t-3h]
        la, lo = np.radians(geo.at[sid, "lat"]), np.radians(geo.at[sid, "lon"])
        d = 2 * 6371 * np.arcsin(np.sqrt(np.sin((flat - la) / 2) ** 2 + np.cos(la) * np.cos(flat) * np.sin((flon - lo) / 2) ** 2))
        m = d <= 300
        brg = bearing_deg(la, lo, flat[m], flon[m])
        wh = w.reindex(pd.DatetimeIndex(fires.hr.to_numpy()[m]))
        wind_from = (np.degrees(np.arctan2(-wh.u.to_numpy(), -wh.v.to_numpy())) + 360) % 360
        weight = np.clip(np.cos(np.radians(brg - wind_from)), 0, None)
        hourly = pd.Series(np.nan_to_num(weight), index=fires.hr.to_numpy()[m]).groupby(level=0).sum()
        hrs = pd.date_range(f.min() - pd.Timedelta("80h"), f.max(), freq="h").astype("datetime64[us]")
        out["fire_upwind300_24h"][idx] = hourly.reindex(hrs, fill_value=0.0).rolling(24, min_periods=1).sum().shift(3).reindex(f).to_numpy()

    res = pd.DataFrame(out)
    res.insert(0, "StationId", keys.StationId.values)
    res.insert(1, "Datetime", keys.Datetime.values)
    res.to_parquet(OUT / "features_weather.parquet", index=False)
    strict = [n for n in names if not n.startswith("fc_")]
    print(f"Wrote {OUT / 'features_weather.parquet'}: {len(res):,} rows | {len(strict)} strict features + "
          f"{len(names) - len(strict)} ablation-only (fc_) features")
    print("missing share (strict):", res[strict].isna().mean().max().round(4), "| (fc_):", res[[n for n in names if n.startswith('fc_')]].isna().mean().max().round(4))


if __name__ == "__main__":
    main()
