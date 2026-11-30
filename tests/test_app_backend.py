"""Smoke test for the Streamlit app's backend (live inference path). Run:
    .venv\\Scripts\\python.exe tests\\test_app_backend.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import backend as B  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append((name, "PASS" if ok else "FAIL", detail))


t0 = time.perf_counter()
M = B.load_models()
check("models load", len(M["reg"]) == 5 and len(M["cls"]) == 5, f"{time.perf_counter() - t0:.1f}s, {len(M['feats'])} features")
S = B.stations()
check("station list", len(S) > 80 and S.lat.notna().all(), f"{len(S)} stations, {int((S.known == 0).sum())} new")
best = B.best_model()
check("best model chosen on validation", best in B.MODEL_NAMES, best)

t0 = time.perf_counter()
df = B.station_rows("DL015")
P = B.predict(M, df)
check("station rows + live predictions", len(df) > 5000 and P.notna().all().all(), f"{len(df):,} rows in {time.perf_counter() - t0:.1f}s")

# live predictions must match the benchmark's saved test predictions for the same rows
tp = pd.read_parquet(B.ROOT / "reports" / "predictions" / "test_predictions.parquet", columns=["StationId", "Datetime", f"pred_{best}"])
tp = tp[tp.StationId == "DL015"].merge(pd.DataFrame({"Datetime": df.Datetime, "live": P[f"pred_{best}"].to_numpy()}), on="Datetime")
diff = np.abs(np.clip(tp[f"pred_{best}"], 0, None) - tp.live).max()
check("live predictions = benchmark predictions", diff < 0.01, f"{len(tp):,} rows, max diff {diff:.4f}")

day = df[(df.target_time >= "2019-11-03") & (df.target_time < "2019-11-04")]
check("one day = up to 24 hourly forecasts", 0 < len(day) <= 24, f"{len(day)} rows on 3 Nov 2019")

row = day.iloc[[9]]
contrib, base = B.explain(M, row, best)
pred = M["reg"][best].predict(B.matrix(M, row, best))[0]
check("SHAP: base + contributions = forecast", abs(base + contrib.sum() - pred) < 0.05, f"{base:.1f} + {contrib.sum():.1f} = {pred:.1f}")
for m in ("DecisionTree", "HistGradientBoosting"):
    c, b0 = B.explain(M, row, m)
    p = M["reg"][m].predict(B.matrix(M, row, m))[0]
    check(f"SHAP additivity {m}", abs(b0 + c.sum() - p) < 0.05)

sc = B.scenario(row, blh=0.3, wind=0.5, rain=0.0)
p0, p1 = B.predict(M, row)[f"pred_{best}"].iloc[0], B.predict(M, sc)[f"pred_{best}"].iloc[0]
check("what-if: shallower BLH + calmer wind does not lower the forecast", p1 >= p0 - 1, f"{p0:.0f} -> {p1:.0f}")

t0 = time.perf_counter()
bd = B.rows_at(pd.Timestamp("2019-11-02 09:00"))
bp = B.predict(M, bd)
check("all-station board", len(bd) > 50, f"{len(bd)} stations in {time.perf_counter() - t0:.1f}s")
check("AQI categories", [B.category(v)[0] for v in (20, 55, 85, 100, 200, 400)] ==
      ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"])

w = max(len(n) for n, _, _ in results)
for name, status, detail in results:
    print(f"{status}  {name:<{w}}  {detail}")
print(f"\n{sum(s == 'PASS' for _, s, _ in results)}/{len(results)} checks passed")
raise SystemExit(0 if all(s == "PASS" for _, s, _ in results) else 1)
