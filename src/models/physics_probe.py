"""Analysis F follow-up: are the SHAP directions that contradict physics real, or model artifacts?

For the chosen model (XGBoost) on 6,000 test-year rows at known stations, by regime, this compares:
  - rho(value, SHAP): what the model learned for that feature, holding the other features
  - rho(value, target): what the raw data says
Output: reports/tables/physics_probe.csv
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.dataset as pds
import xgboost as xgb
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))
FEATURES = ["w_wspd", "w_wspd_mean24", "w_blh", "w_blh_mean24", "w_rain_sum24", "fire_n300_72h", "fire_upwind300_24h"]
IGP = ["Delhi", "Gurugram", "Lucknow", "Patna", "Amritsar"]


def main() -> None:
    feats = joblib.load(ROOT / "models" / "preprocess_pca.joblib")["features"]
    m = joblib.load(ROOT / "models" / "XGBoost_reg.joblib")
    t = pds.dataset(ROOT / "data" / "processed" / "test.parquet").to_table(filter=pds.field("known_station") == 1)
    S = t.take(np.sort(np.random.default_rng(0).choice(t.num_rows, 6000, replace=False))).to_pandas()
    del t
    c = m.get_booster().predict(xgb.DMatrix(S[feats].to_numpy(np.float32), missing=np.nan), pred_contribs=True)[:, :-1]
    sh = pd.DataFrame(c, columns=feats)
    mon = S.Datetime.dt.month
    S["regime"] = np.select([mon.isin([10, 11]) & S.City.isin(IGP), mon.isin([6, 7, 8, 9])],
                            ["Oct-Nov, north India", "monsoon"], "rest of year")
    r = lambda a, b: spearmanr(a, b, nan_policy="omit").statistic  # noqa: E731
    rows = []
    for f in FEATURES:
        for k, g in [("all", S)] + list(S.groupby("regime")):
            rows.append({"feature": f, "regime": k, "n": len(g), "rho(value, SHAP)": r(g[f], sh.loc[g.index, f]),
                         "rho(value, target)": r(g[f], g.y_pm25_t24), "mean |SHAP|": sh.loc[g.index, f].abs().mean()})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "reports" / "tables" / "physics_probe.csv", index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
