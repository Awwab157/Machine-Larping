"""Leave-one-city-out robustness check (D13) for the chosen model (XGBoost, picked on validation).

For each city with training stations:
  - retrain XGBoost (tuned hyperparameters) on the training sample WITHOUT that city;
  - score it on that city's test-year rows (its known stations);
  - compare with the normal model (trained with the city) and with persistence on the same rows.
The held-out city is treated as a new city: its station profile is replaced by the all-India
month x hour training profile (profile_level = 2), as the D19 fallback would give a city with no history.
Its own recent readings (lags, neighbours) stay, because a newly monitored city has those at forecast time.
Output: reports/tables/loco.csv
"""
import ast
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.dataset as pds

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import make  # noqa: E402
from common import ROOT, TAB, feature_lists, load, reg_metrics  # noqa: E402

MODEL = "XGBoost"
MIN_TEST_ROWS = 2000


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    tr = load("train")
    feats, _ = feature_lists(tr.columns)
    params = ast.literal_eval(pd.read_csv(TAB / "best_params.csv", index_col=0).params[MODEL])
    full = joblib.load(ROOT / "models" / f"{MODEL}_reg.joblib")

    clean = pd.read_parquet(ROOT / "data" / "interim" / "station_hour_clean.parquet", columns=["StationId", "Datetime", "PM2.5"])
    clean = clean[clean.Datetime < "2019-01-01"]
    city_of = pd.read_csv(ROOT / "data" / "external" / "stations_geo.csv").set_index("StationId").City
    clean["City"] = clean.StationId.map(city_of)

    test = pds.dataset(ROOT / "data" / "processed" / "test.parquet")
    rows = []
    for city in tr.City.value_counts().index:
        te = test.to_table(filter=(pds.field("City") == city) & (pds.field("known_station") == 1)).to_pandas()
        if len(te) < MIN_TEST_ROWS:
            log(f"{city}: only {len(te)} test rows, skipped")
            continue
        # all-India profile from training years, excluding the held-out city
        c = clean[clean.City != city]
        gp = c.groupby([c.Datetime.dt.month, c.Datetime.dt.hour])["PM2.5"].median()
        tt = te.Datetime + pd.Timedelta(hours=24)
        te_new = te.copy()
        te_new["station_profile_PM25"] = gp.reindex(pd.MultiIndex.from_arrays([tt.dt.month, tt.dt.hour])).to_numpy()
        te_new["profile_level"] = 2

        t0 = time.perf_counter()
        trc = tr[tr.City != city]
        m = make(MODEL, params, "reg").fit(trc[feats].to_numpy(np.float32), trc.y_pm25_t24.to_numpy())
        y = te.y_pm25_t24.to_numpy()
        persist = np.where(np.isnan(te.PM25), te.station_profile_PM25, te.PM25)
        res = {
            "city held out (new city)": m.predict(te_new[feats].to_numpy(np.float32)),
            "city in training (main model)": full.predict(te[feats].to_numpy(np.float32)),
            "persistence": persist,
        }
        for name, p in res.items():
            rows.append({"city": city, "variant": name, "train_rows": len(trc), **reg_metrics(y, p)})
        r = {k: np.sqrt(np.mean((v - y) ** 2)) for k, v in res.items()}
        log(f"{city:<20} n={len(te):>7,}  held-out {r['city held out (new city)']:.1f} | in-training "
            f"{r['city in training (main model)']:.1f} | persistence {r['persistence']:.1f}  ({time.perf_counter() - t0:.0f}s)")
        pd.DataFrame(rows).to_csv(TAB / "loco.csv", index=False)
    log("leave-one-city-out complete")


if __name__ == "__main__":
    main()
