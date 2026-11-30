"""Why is our R2 about 0.63 when others report about 0.8? Re-score the SAME forecasts (and one
retrained model) under the setups other projects commonly use. Nothing here changes our protocol.

Output: reports/tables/r2_context.csv
"""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import make  # noqa: E402
from common import ROOT, TAB, feature_lists, load  # noqa: E402


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def main() -> None:
    rows = []
    add = lambda setup, val, note: rows.append({"setup": setup, "R2": round(float(val), 3), "note": note})  # noqa: E731
    tp = pd.read_parquet(ROOT / "reports" / "predictions" / "test_predictions.parquet")
    k = tp[tp.known_station == 1].copy()
    y = k.y_pm25_t24
    for m in ["XGBoost", "RandomForest"]:
        add(f"Ours: hourly PM2.5, t+24 h, test year, known stations ({m})", r2(y, k[f"pred_{m}"]), "our headline protocol")
    add("Persistence baseline, same rows", r2(y, k.pred_persistence), "")

    # 1. log scale: R2 computed on log(PM2.5) instead of PM2.5
    add("Same XGBoost forecasts, R2 on log(1+PM2.5)", r2(np.log1p(y), np.log1p(k.pred_XGBoost.clip(lower=0))),
        "no gain here: the log scale does not explain higher R2")

    # 2. daily means: average the 24 hourly forecasts of each station-day
    k["day"] = (k.Datetime + pd.Timedelta(hours=24)).dt.floor("D")
    d = k.groupby(["StationId", "day"]).agg(y=("y_pm25_t24", "mean"), p=("pred_XGBoost", "mean"), n=("y_pm25_t24", "size"))
    d = d[d.n >= 18]
    add("Same XGBoost forecasts, scored as daily means per station", r2(d.y, d.p), f"{len(d):,} station-days with >= 18 hours")

    # 3. pooled over all cities vs within the big city: R2 depends on how varied the test set is
    dl = k[k.City == "Delhi"]
    add("Same XGBoost forecasts, Delhi only", r2(dl.y_pm25_t24, dl.pred_XGBoost), "lower: a single city spans a narrower range of conditions")

    # 4. random split instead of chronological: train and test on shuffled rows of the SAME period
    tr = load("train")
    feats, fc = feature_lists(tr.columns)
    params = ast.literal_eval(pd.read_csv(TAB / "best_params.csv", index_col=0).params["XGBoost"])
    rng = np.random.default_rng(0)
    is_test = rng.random(len(tr)) < 0.2
    a, b = tr[~is_test], tr[is_test]
    m = make("XGBoost", params, "reg").fit(a[feats].to_numpy(np.float32), a.y_pm25_t24.to_numpy())
    add("XGBoost retrained, random 80/20 row split of 2015-2018", r2(b.y_pm25_t24, m.predict(b[feats].to_numpy(np.float32))),
        "shuffled rows: neighbouring hours and same-city stations on both sides")

    # 5. perfect weather: weather at the target time (from the ablation run, if present)
    ab = TAB / "ablation.csv"
    if ab.exists():
        x = pd.read_csv(ab)
        x = x[(x.model == "XGBoost") & (x.eval_set == "test_known") & x.variant.str.startswith("all + perfect")]
        if len(x):
            add("XGBoost + observed weather at t+24 h (perfect forecast)", x.R2.iloc[0], "leaks future weather unless framed as a nowcast")

    # 6. shorter horizon: persistence alone at 1 h (from the EDA, notebook 02)
    add("Persistence alone at a 1 h horizon (EDA)", 0.87, "a 1 h task is easy; persistence needs no model")

    out = pd.DataFrame(rows)
    out.to_csv(TAB / "r2_context.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
