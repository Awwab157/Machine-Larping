"""Build the non-weather feature table for the 24 h-ahead PM2.5 forecast.

Each row is (station, forecast time t). The target is PM2.5 at t + 24 h. Every feature uses
only information available at t (see the leakage audit in DECISIONS.md / notebook 04).

Implements: D4/D5 (target), D9/D11 (causal diurnal-adjusted forward fill, max 6 h),
D12 (split labels + 24 h buffer), training-only profiles.
Weather features are merged later by src/features/add_weather.py.

Output: data/processed/features_noweather.parquet
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INT, EXT, RAW = ROOT / "data" / "interim", ROOT / "data" / "external", ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

POLL = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene"]
HORIZON = 24
FILL_LIMIT = 6
TRAIN_END, VAL_END, TEST_END = pd.Timestamp("2019-01-01"), pd.Timestamp("2019-07-01"), pd.Timestamp("2020-07-01")
POOR = 90.0  # CPCB PM2.5 breakpoint for "Poor" (91-120)
F32 = np.float32


def safe(name: str) -> str:
    return name.replace(".", "")  # PM2.5 -> PM25 in column names


def split_of(ts: pd.Series) -> np.ndarray:
    return np.select([ts < TRAIN_END, ts < VAL_END, ts < TEST_END], ["train", "val", "test"], "out")


def shifted(x: np.ndarray, sid: np.ndarray, k: int) -> np.ndarray:
    """x shifted k rows down (value k hours earlier), NaN across station boundaries. Grid is complete hourly."""
    out = np.full_like(x, np.nan, dtype=float)
    if k > 0:
        out[k:] = x[:-k]
        out[k:][sid[k:] != sid[:-k]] = np.nan
    else:
        k = -k
        out[:-k] = x[k:]
        out[:-k][sid[:-k] != sid[k:]] = np.nan
    return out


def rolling(x: np.ndarray, pos: np.ndarray, w: int, fn: str) -> np.ndarray:
    """Trailing window of w hours ending at t (inclusive). First w-1 hours of each station are NaN."""
    r = getattr(pd.Series(x).rolling(w, min_periods=w // 2), fn)().to_numpy(copy=True)
    r[pos < w - 1] = np.nan
    return r


def profiles(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Station, city and all-India x month x hour medians from the TRAINING period only."""
    tr = df[df.Datetime < TRAIN_END]
    st = tr.groupby(["StationId", "month", "hour"])[cols].median()
    ct = tr.groupby(["City", "month", "hour"])[cols].median()
    gl = tr.groupby(["month", "hour"])[cols].median()
    return st, ct, gl


def lookup(df, profs, col, month, hour, return_level=False):
    """Profile value with fallback station -> city -> all-India (D19). Level: 0 station, 1 city, 2 all-India.
    Without the last fallback, station-months and new cities with no training history stayed NaN, a
    missing pattern never seen in training that XGBoost routed badly."""
    st_prof, ct_prof, gl_prof = profs
    k1 = pd.MultiIndex.from_arrays([df.StationId, month, hour])
    k2 = pd.MultiIndex.from_arrays([df.City, month, hour])
    k3 = pd.MultiIndex.from_arrays([month, hour])
    v = st_prof[col].reindex(k1).to_numpy()
    c = ct_prof[col].reindex(k2).to_numpy()
    g = gl_prof[col].reindex(k3).to_numpy()
    level = np.where(~np.isnan(v), 0, np.where(~np.isnan(c), 1, 2)).astype(np.int8)
    out = np.where(level == 0, v, np.where(level == 1, c, g))
    return (out, level) if return_level else out


def diurnal_ffill(x: np.ndarray, prof: np.ndarray, sid: np.ndarray) -> np.ndarray:
    """Causal fill: carry forward the last observed anomaly (x - profile) for at most FILL_LIMIT hours."""
    p = np.nan_to_num(prof, nan=0.0)  # no profile -> plain forward fill
    anom = pd.Series(x - p)
    filled = anom.groupby(sid).ffill(limit=FILL_LIMIT).to_numpy() + p
    return np.where(np.isnan(x), filled, x)


def fire_features(df: pd.DataFrame) -> dict:
    """Fire counts/FRP within 100 and 300 km in trailing windows ending 3 h before t (FIRMS latency)."""
    geo = pd.read_csv(EXT / "stations_geo.csv").set_index("StationId")
    fires = pd.concat(pd.read_csv(p, usecols=["latitude", "longitude", "acq_date", "acq_time", "frp", "confidence"])
                      for p in sorted((RAW / "firms").glob("modis_*_India.csv")))
    fires = fires[fires.confidence >= 30]  # drop low-confidence detections
    hhmm = fires.acq_time.astype(int)
    fires["t_utc"] = pd.to_datetime(fires.acq_date) + pd.to_timedelta(hhmm // 100, "h") + pd.to_timedelta(hhmm % 100, "min")
    flat, flon = np.radians(fires.latitude.to_numpy()), np.radians(fires.longitude.to_numpy())

    t_utc = df.Datetime - pd.Timedelta(hours=5, minutes=30)  # CPCB is IST
    out = {k: np.full(len(df), np.nan, dtype=F32) for k in
           ["fire_n100_24h", "fire_n300_24h", "fire_frp300_24h", "fire_n100_72h", "fire_n300_72h", "fire_frp300_72h"]}
    for sid, idx in df.groupby("StationId").indices.items():
        la, lo = np.radians(geo.at[sid, "lat"]), np.radians(geo.at[sid, "lon"])
        d = 2 * 6371 * np.arcsin(np.sqrt(np.sin((flat - la) / 2) ** 2 + np.cos(la) * np.cos(flat) * np.sin((flon - lo) / 2) ** 2))
        near = fires.loc[d <= 300, ["t_utc", "frp"]].assign(km=d[d <= 300])
        hrs = pd.date_range((t_utc.iloc[idx].min() - pd.Timedelta("80h")).floor("h"), t_utc.iloc[idx].max().ceil("h"), freq="h")
        b = near.assign(hr=near.t_utc.dt.floor("h"))
        n100 = b[b.km <= 100].groupby("hr").size().reindex(hrs, fill_value=0)
        n300 = b.groupby("hr").size().reindex(hrs, fill_value=0)
        f300 = b.groupby("hr").frp.sum().reindex(hrs, fill_value=0.0)
        # window (t-3h-W, t-3h]: shift by 3 h latency, then trailing sum
        q = t_utc.iloc[idx].dt.floor("h")
        for w in (24, 72):
            for name, s in [(f"fire_n100_{w}h", n100), (f"fire_n300_{w}h", n300), (f"fire_frp300_{w}h", f300)]:
                out[name][idx] = s.rolling(w, min_periods=1).sum().shift(3).reindex(q).to_numpy()
    return out


def main() -> None:
    df = pd.read_parquet(INT / "station_hour_clean.parquet")
    st = pd.read_csv(RAW / "cpcb" / "stations.csv")[["StationId", "City"]]
    geo = pd.read_csv(EXT / "stations_geo.csv")[["StationId", "lat", "lon"]]
    df = df.merge(st, on="StationId", how="left").merge(geo, on="StationId", how="left")
    df = df.sort_values(["StationId", "Datetime"]).reset_index(drop=True)
    df["month"], df["hour"] = df.Datetime.dt.month, df.Datetime.dt.hour
    sid = df.StationId.to_numpy()
    pos = df.groupby("StationId").cumcount().to_numpy()
    print(f"loaded {len(df):,} rows")

    profs = profiles(df, POLL)
    F = {}

    # --- target (never imputed) -------------------------------------------------------
    raw_pm = df["PM2.5"].to_numpy(dtype=float)
    F["y_pm25_t24"] = shifted(raw_pm, sid, -HORIZON)
    target_time = df.Datetime + pd.Timedelta(hours=HORIZON)

    # --- current pollutants: missing flags + causal fill -------------------------------
    filled = {}
    for c in POLL:
        x = df[c].to_numpy(dtype=float)
        F[f"miss_{safe(c)}"] = np.isnan(x).astype(np.int8)
        prof = lookup(df, profs, c, df.month, df.hour)
        filled[c] = diurnal_ffill(x, prof, sid)
        F[safe(c)] = filled[c]
    for c in ["PM2.5", "PM10", "NO", "NOx", "SO2"]:
        F[f"censored_{safe(c)}"] = df[f"censored_{c}"].to_numpy()

    # --- lags and changes (from the filled series, only past rows) ---------------------
    pm = filled["PM2.5"]
    for k in [1, 2, 3, 6, 12, 24, 48, 168]:
        F[f"PM25_lag{k}"] = shifted(pm, sid, k)
    F["PM25_chg3"] = pm - F["PM25_lag3"]
    F["PM25_chg24"] = pm - F["PM25_lag24"]
    for c in ["PM10", "NO2", "CO", "O3"]:
        for k in [1, 3, 6, 24]:
            F[f"{safe(c)}_lag{k}"] = shifted(filled[c], sid, k)

    # --- rolling statistics, windows ending at t ----------------------------------------
    for w in [6, 24, 72, 168]:
        for fn in ["mean", "std", "max"]:
            F[f"PM25_roll{fn}{w}"] = rolling(pm, pos, w, fn)
    for c in ["PM10", "NO2", "CO"]:
        F[f"{safe(c)}_rollmean24"] = rolling(filled[c], pos, 24, "mean")

    # --- same-city neighbours at t (own station excluded) -------------------------------
    tmp = pd.DataFrame({"City": df.City, "Datetime": df.Datetime, "v": pm})
    g = tmp.groupby(["City", "Datetime"])["v"]
    csum, ccnt = g.transform("sum").to_numpy(), g.transform("count").to_numpy()
    own = ~np.isnan(pm)
    n_other = ccnt - own
    nb = np.where(n_other > 0, (csum - np.nan_to_num(pm)) / np.where(n_other > 0, n_other, 1), np.nan)
    F["city_nb_PM25"] = nb
    F["city_nb_PM25_rollmean24"] = rolling(nb, pos, 24, "mean")
    F["city_n_stations_reporting"] = n_other.astype(F32)

    # --- calendar of the TARGET time (known in advance) ---------------------------------
    cal = pd.read_csv(EXT / "calendar_india_2014_2020.csv", parse_dates=["date"]).set_index("date")
    td = target_time.dt.normalize()
    hr, dow, doy = target_time.dt.hour, target_time.dt.day_of_week, target_time.dt.day_of_year
    F["hour_sin"], F["hour_cos"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
    F["dow_sin"], F["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    F["doy_sin"], F["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    F["month"] = target_time.dt.month.to_numpy()
    F["is_weekend"] = (dow >= 5).astype(np.int8).to_numpy()
    for c in ["is_holiday", "days_to_diwali", "covid_stringency"]:
        F[c] = cal[c].reindex(td).to_numpy()
    F["days_to_diwali"] = np.clip(F["days_to_diwali"], -60, 60)

    # --- station context (training-only profile at the target hour) ---------------------
    F["lat"], F["lon"] = df.lat.to_numpy(), df.lon.to_numpy()
    F["station_profile_PM25"], F["profile_level"] = lookup(df, profs, "PM2.5", target_time.dt.month,
                                                           target_time.dt.hour, return_level=True)

    # --- fires -------------------------------------------------------------------------
    F.update(fire_features(df))
    print("fire features done")

    # --- assemble ----------------------------------------------------------------------
    out = pd.DataFrame({k: (v.astype(F32) if np.asarray(v).dtype.kind == "f" else v) for k, v in F.items()})
    out.insert(0, "StationId", df.StationId.values)
    out.insert(1, "City", df.City.values)
    out.insert(2, "Datetime", df.Datetime.values)
    out["y_poor_t24"] = np.where(np.isnan(out.y_pm25_t24), np.nan, (out.y_pm25_t24 > POOR).astype(F32))
    s_t, s_y = split_of(df.Datetime), split_of(target_time)
    out["split"] = np.where(s_t == s_y, s_t, "buffer")
    out = out[out.y_pm25_t24.notna() & out.split.isin(["train", "val", "test"])].reset_index(drop=True)

    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT / "features_noweather.parquet", index=False)
    feats = [c for c in out.columns if c not in ("StationId", "City", "Datetime", "split", "y_pm25_t24", "y_poor_t24")]
    print(f"\nWrote {OUT / 'features_noweather.parquet'}: {len(out):,} rows, {len(feats)} features")
    print(out.split.value_counts().to_string())
    print(f"'Poor or worse' share by split:\n{out.groupby('split').y_poor_t24.mean().round(3).to_string()}")


if __name__ == "__main__":
    main()
