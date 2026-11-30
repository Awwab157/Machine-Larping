"""Leakage and correctness checks for data/processed/features_noweather.parquet.

Each check recomputes a feature independently from the cleaned hourly table for a random
sample of rows and compares it with the stored value. Run:
    .venv\\Scripts\\python.exe tests\\test_leakage.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
F = pd.read_parquet(ROOT / "data" / "processed" / "features_noweather.parquet")
C = pd.read_parquet(ROOT / "data" / "interim" / "station_hour_clean.parquet").set_index(["StationId", "Datetime"]).sort_index()
rng = np.random.default_rng(0)
S = F.sample(3000, random_state=1)
results = []


def check(name, ok, detail=""):
    results.append((name, "PASS" if ok else "FAIL", detail))


def raw(sid, t, col="PM2.5"):
    try:
        return C.at[(sid, t), col]
    except KeyError:
        return np.nan


# 1. Target is the raw PM2.5 exactly 24 h after t
y_true = np.array([raw(r.StationId, r.Datetime + pd.Timedelta("24h")) for r in S.itertuples()])
check("target = raw PM2.5 at t+24h", np.allclose(S.y_pm25_t24, y_true, atol=0.01))

# 2. Lag-24 equals the PM2.5 observed 24 h before t (where it was observed, so no fill involved)
lag = np.array([raw(r.StationId, r.Datetime - pd.Timedelta("24h")) for r in S.itertuples()])
m = ~np.isnan(lag)
check("PM25_lag24 = raw PM2.5 at t-24h", np.allclose(S.PM25_lag24.to_numpy()[m], lag[m], atol=0.01), f"{m.sum()} observed rows")

# 3. Current value at t is the observation at t (not t+1)
cur = np.array([raw(r.StationId, r.Datetime) for r in S.itertuples()])
m = ~np.isnan(cur)
check("PM25 at t = raw PM2.5 at t", np.allclose(S.PM25.to_numpy()[m], cur[m], atol=0.01))

# 4. Rolling 24 h mean covers [t-23h, t] only: recompute where all 24 raw values exist
ok, n = True, 0
for r in S.itertuples():
    w = C.loc[r.StationId]["PM2.5"].loc[r.Datetime - pd.Timedelta("23h"):r.Datetime]
    if len(w) == 24 and w.notna().all():
        n += 1
        ok &= abs(w.mean() - r.PM25_rollmean24) < 0.05
check("PM25_rollmean24 uses t-23h..t only", ok and n > 100, f"{n} complete windows")

# 5. Imputation is causal: recompute every filled value from the PAST only
#    expected(t) = x(j) - profile(j) + profile(t), j = last observed hour in [t-6h, t-1h]
cl = C.reset_index()
st_city = pd.read_csv(ROOT / "data" / "raw" / "cpcb" / "stations.csv").set_index("StationId").City
trn = cl[cl.Datetime < "2019-01-01"].assign(City=lambda d: d.StationId.map(st_city))
sp = trn.groupby(["StationId", trn.Datetime.dt.month, trn.Datetime.dt.hour])["PM2.5"].median()
cp = trn.groupby(["City", trn.Datetime.dt.month, trn.Datetime.dt.hour])["PM2.5"].median()
gp = trn.groupby([trn.Datetime.dt.month, trn.Datetime.dt.hour])["PM2.5"].median()


def prof_at(sid, t):
    """Training-only profile, station -> city -> all-India (D19)."""
    v = sp.get((sid, t.month, t.hour), np.nan)
    if np.isnan(v):
        v = cp.get((st_city[sid], t.month, t.hour), np.nan)
    if np.isnan(v):
        v = gp.get((t.month, t.hour), np.nan)
    return 0.0 if np.isnan(v) else v


miss = F[(F.miss_PM25 == 1)].sample(400, random_state=3)
ok, n = True, 0
for r in miss.itertuples():
    s = C.loc[r.StationId]["PM2.5"].loc[r.Datetime - pd.Timedelta("6h"):r.Datetime - pd.Timedelta("1h")].dropna()
    expected = np.nan if s.empty else s.iloc[-1] - prof_at(r.StationId, s.index[-1]) + prof_at(r.StationId, r.Datetime)
    n += 1
    ok &= (np.isnan(expected) and np.isnan(r.PM25)) or abs(expected - r.PM25) < 0.05
check("imputed values = past-only diurnal-adjusted fill", ok, f"{n} missing-at-t rows recomputed")

# 6. Imputation fills at most 6 h into a gap
gap_rows = F[(F.miss_PM25 == 1)]
filled_share = gap_rows.PM25.notna().mean()
check("fill limit respected (some long-gap rows stay NaN)", 0 < filled_share < 1, f"{filled_share:.1%} of missing-at-t rows filled")

# 7. Split buffer: target time never crosses into a later split
tgt = F.Datetime + pd.Timedelta("24h")
check("train targets end before 2019-01-01", (tgt[F.split == "train"] < "2019-01-01").all())
check("val targets inside 2019-01-01..2019-07-01", tgt[F.split == "val"].between("2019-01-01", "2019-07-01", inclusive="left").all())
check("test targets inside 2019-07-01..2020-07-01", tgt[F.split == "test"].between("2019-07-01", "2020-07-01", inclusive="left").all())

# 8. Station profile is computed from training years only: recompute for a few stations
ok, n = True, 0
for r in S[S.split == "test"].head(300).itertuples():
    t2 = r.Datetime + pd.Timedelta("24h")
    v = sp.get((r.StationId, t2.month, t2.hour), np.nan)
    if not np.isnan(v):
        n += 1
        ok &= abs(v - r.station_profile_PM25) < 0.01
check("station profile = training-period median", ok and n > 50, f"{n} test rows compared")

# 9. Fire features only count detections at least 3 h before t
fires = pd.concat(pd.read_csv(p, usecols=["latitude", "longitude", "acq_date", "acq_time", "confidence"])
                  for p in sorted((ROOT / "data" / "raw" / "firms").glob("modis_*_India.csv")))
fires = fires[fires.confidence >= 30]
hhmm = fires.acq_time.astype(int)
fires["t_utc"] = pd.to_datetime(fires.acq_date) + pd.to_timedelta(hhmm // 100, "h") + pd.to_timedelta(hhmm % 100, "min")
geo = pd.read_csv(ROOT / "data" / "external" / "stations_geo.csv").set_index("StationId")
ok, n = True, 0
for r in S.sample(150, random_state=2).itertuples():
    la, lo = np.radians(geo.at[r.StationId, "lat"]), np.radians(geo.at[r.StationId, "lon"])
    fl, fo = np.radians(fires.latitude.to_numpy()), np.radians(fires.longitude.to_numpy())
    d = 2 * 6371 * np.arcsin(np.sqrt(np.sin((fl - la) / 2) ** 2 + np.cos(la) * np.cos(fl) * np.sin((fo - lo) / 2) ** 2))
    t_utc = (r.Datetime - pd.Timedelta(hours=5, minutes=30)).floor("h")
    hr = fires.t_utc.dt.floor("h")
    win = (d <= 300) & (hr <= t_utc - pd.Timedelta("3h")) & (hr > t_utc - pd.Timedelta("27h"))
    n += 1
    ok &= int(win.sum()) == int(r.fire_n300_24h)
check("fire_n300_24h counts fires in (t-27h, t-3h] only", ok, f"{n} rows recomputed")

# 10. Excluded columns are absent
check("AQI / AQI_Bucket not in features", not {"AQI", "AQI_Bucket"} & set(F.columns))

# 11. Sanity: no feature is suspiciously close to the target
feats = [c for c in F.columns if c not in ("StationId", "City", "Datetime", "split", "y_pm25_t24", "y_poor_t24")]
corr = F.loc[F.split == "train", feats + ["y_pm25_t24"]].sample(200_000, random_state=0).corr(numeric_only=True)["y_pm25_t24"].drop("y_pm25_t24").abs()
top = corr.sort_values(ascending=False).head(5).round(3).to_dict()
check("no feature has |corr| > 0.95 with target", corr.max() < 0.95, f"top: {top}")

w = max(len(n) for n, _, _ in results)
for name, status, detail in results:
    print(f"{status}  {name:<{w}}  {detail}")
print(f"\n{sum(s == 'PASS' for _, s, _ in results)}/{len(results)} checks passed")
raise SystemExit(0 if all(s == "PASS" for _, s, _ in results) else 1)
