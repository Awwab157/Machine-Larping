"""Leakage and correctness checks for data/processed/features_weather.parquet.
Run:  .venv\\Scripts\\python.exe tests\\test_weather.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
W = pd.read_parquet(P / "features_weather.parquet")
K = pd.read_parquet(P / "features_noweather.parquet", columns=["StationId", "Datetime", "fire_n300_24h"])
cells = pd.read_csv(ROOT / "data" / "raw" / "era5" / "station_cells.csv").set_index("StationId")
results = []


def check(name, ok, detail=""):
    results.append((name, "PASS" if ok else "FAIL", detail))


def era5(cell_id):
    w = pd.concat(pd.read_parquet(p) for p in sorted((ROOT / "data" / "raw" / "era5" / cell_id).glob("*.parquet")))
    w = w.drop_duplicates("datetime_utc").set_index("datetime_utc").sort_index()
    w.index = w.index.astype("datetime64[us]")
    return w


check("rows align with features_noweather", W.StationId.equals(K.StationId) and W.Datetime.equals(K.Datetime))
check("strict and ablation columns are separated by the fc_ prefix",
      all(c.startswith(("w_", "fire_", "fc_")) for c in W.columns[2:]))

S = W.sample(1500, random_state=0)
cache, ok_now, ok_roll, ok_fc, ok_future = {}, True, True, True, 0
for r in S.itertuples():
    cid = cells.at[r.StationId, "cell_id"]
    if cid not in cache:
        cache[cid] = era5(cid)
    e = cache[cid]
    t_utc = r.Datetime - pd.Timedelta(hours=5, minutes=30)
    f = t_utc.floor("h")
    # strict value = ERA5 hour at or before t (never the hour after)
    ok_now &= abs(e.at[f, "temperature_2m"] - r.w_temp) < 0.01 and abs(e.at[f, "boundary_layer_height"] - r.w_blh) < 0.5
    if f + pd.Timedelta("1h") in e.index and abs(e.at[f + pd.Timedelta("1h"), "temperature_2m"] - r.w_temp) < 1e-6 \
            and abs(e.at[f, "temperature_2m"] - e.at[f + pd.Timedelta("1h"), "temperature_2m"]) > 0.05:
        ok_future += 1  # would mean the feature used the later hour
    win = e.loc[f - pd.Timedelta("23h"):f, "boundary_layer_height"]
    if len(win) == 24:
        ok_roll &= abs(win.mean() - r.w_blh_mean24) < 0.5
    a, b = f + pd.Timedelta("24h"), f + pd.Timedelta("25h")
    if a in e.index and b in e.index:
        ok_fc &= abs(0.5 * (e.at[a, "temperature_2m"] + e.at[b, "temperature_2m"]) - r.fc_temp) < 0.01

check("w_* = latest ERA5 hour at or before t", ok_now, f"{len(S)} rows")
check("w_* never taken from the hour after t", ok_future == 0)
check("w_blh_mean24 covers the 24 ERA5 hours up to t", ok_roll)
check("fc_* = weather at the target time t+24 (ablation only)", ok_fc)

up, n300 = W.fire_upwind300_24h.to_numpy(), K.fire_n300_24h.to_numpy()
check("0 <= upwind fire count <= total fire count", (up >= -1e-6).all() and (up <= n300 + 1e-3).all())
dl = W.Datetime.dt.month.isin([10, 11]) & W.StationId.str.startswith("DL")
share = W.loc[dl, "fire_upwind300_24h"].sum() / max(K.loc[dl, "fire_n300_24h"].sum(), 1)
check("Delhi Oct-Nov: a large share of nearby fires are upwind (NW monsoon-withdrawal winds)", share > 0.3, f"upwind share {share:.2f}")

w = max(len(n) for n, _, _ in results)
for name, status, detail in results:
    print(f"{status}  {name:<{w}}  {detail}")
print(f"\n{sum(s == 'PASS' for _, s, _ in results)}/{len(results)} checks passed")
raise SystemExit(0 if all(s == "PASS" for _, s, _ in results) else 1)
