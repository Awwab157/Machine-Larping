"""Analysis A: feature-group ablation, perfect-forecast weather, feature selection (D17).

For every model, with its tuned hyperparameters from the benchmark (best_params.csv), refit on the
2.5 lakh training sample with:
  - all features (reference)
  - each feature group removed in turn (feature_group() in common.py)
  - all features + fc_ weather at t+24 ("perfect weather forecast" upper bound; not usable in practice)
  - a selected subset: correlation filter (|r| > 0.95 within the training sample), then permutation
    importance on a validation subsample, keeping the smallest set that reaches 95% of the total.
Scored on validation and on the test year at known stations. PCA results come from the benchmark.

Resumable: each finished (model, variant) is appended to reports/tables/ablation.csv and skipped on rerun.
"""
import ast
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import NATIVE_NAN, SEED, make  # noqa: E402
from common import TAB, TrainMedianImputer, feature_group, feature_lists, load, predict_chunked, reg_metrics  # noqa: E402

OUT = TAB / "ablation.csv"
SEL = TAB / "feature_selection.csv"
ORDER = ["DecisionTree", "HistGradientBoosting", "RandomForest", "XGBoost", "AdaBoost"]  # slowest last


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def select_features(tr, va, feats) -> list[str]:
    """Correlation filter on training, then permutation importance (HistGB) on validation."""
    rng = np.random.default_rng(SEED)
    s = tr.iloc[rng.choice(len(tr), 50_000, replace=False)]
    corr = s[feats].corr().abs()
    tcorr = s[feats].corrwith(s.y_pm25_t24).abs()
    dropped, rows = set(), []
    for i, a in enumerate(feats):
        for b in feats[i + 1:]:
            if a in dropped or b in dropped or not corr.at[a, b] > 0.95:
                continue
            loser = a if tcorr[a] < tcorr[b] else b
            dropped.add(loser)
            rows.append({"feature": loser, "step": "correlation", "detail": f"|r|={corr.at[a, b]:.3f} with {b if loser == a else a}"})
    kept = [f for f in feats if f not in dropped]
    log(f"correlation filter: {len(feats)} -> {len(kept)}")

    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, max_leaf_nodes=63, random_state=SEED)
    m.fit(tr[kept].to_numpy(np.float32), tr.y_pm25_t24.to_numpy())
    v = va.iloc[rng.choice(len(va), 20_000, replace=False)]
    pi = permutation_importance(m, v[kept].to_numpy(np.float32), v.y_pm25_t24.to_numpy(), n_repeats=3,
                                scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=1)
    imp = pd.Series(pi.importances_mean, index=kept).sort_values(ascending=False)
    pos = imp.clip(lower=0)
    cum = pos.cumsum() / pos.sum()
    n_keep = int((cum < 0.95).sum()) + 1
    selected = list(imp.index[:n_keep])
    for f in kept:
        rows.append({"feature": f, "step": "permutation", "detail": f"RMSE +{imp[f]:.3f}",
                     "importance": imp[f], "selected": f in selected})
    for r in rows:
        r.setdefault("selected", False)
    pd.DataFrame(rows).to_csv(SEL, index=False)
    log(f"permutation importance: kept {len(selected)} features covering 95% of total importance")
    return selected


def main() -> None:
    tr = load("train")
    feats, fc = feature_lists(tr.columns)
    va = load("val")
    if SEL.exists():
        s = pd.read_csv(SEL)
        selected = [f for f in feats if f in set(s.loc[s.selected == True, "feature"])]  # noqa: E712
    else:
        selected = select_features(tr, va, feats)

    groups = sorted({feature_group(c) for c in feats})
    variants = {"all features": feats}
    for g in groups:
        variants[f"without {g}"] = [c for c in feats if feature_group(c) != g]
    variants["all + perfect weather forecast (fc_)"] = feats + fc
    variants[f"selected ({len(selected)} features)"] = selected

    cols = feats + fc
    idx = {c: i for i, c in enumerate(cols)}
    imp = TrainMedianImputer().fit(tr[cols])
    te = load("test")
    te = te[te.known_station == 1]
    D = {}
    for name, df in (("train", tr), ("val", va), ("test_known", te)):
        D[name] = {"raw": df[cols].to_numpy(np.float32), "imp": imp.transform(df[cols]), "y": df.y_pm25_t24.to_numpy(float)}
    del tr, va, te
    gc.collect()
    log(f"data ready | {len(variants)} variants x {len(ORDER)} models")

    best = pd.read_csv(TAB / "best_params.csv", index_col=0).params.map(ast.literal_eval)
    done = set()
    if OUT.exists():
        prev = pd.read_csv(OUT)
        done = set(zip(prev.model, prev.variant))
    for model_name in ORDER:
        xkey = "raw" if model_name in NATIVE_NAN else "imp"
        for vname, vcols in variants.items():
            if (model_name, vname) in done:
                continue
            ci = [idx[c] for c in vcols]
            t0 = time.perf_counter()
            m = make(model_name, best[model_name], "reg").fit(D["train"][xkey][:, ci], D["train"]["y"])
            fit_s = time.perf_counter() - t0
            rows = []
            for es in ("val", "test_known"):
                p = predict_chunked(m, D[es][xkey][:, ci])
                rows.append({"model": model_name, "variant": vname, "n_features": len(vcols), "eval_set": es,
                             **reg_metrics(D[es]["y"], p), "fit_s": fit_s})
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            log(f"{model_name:<22} {vname:<45} val RMSE {rows[0]['RMSE']:.2f} | test_known {rows[1]['RMSE']:.2f} | {fit_s:.0f}s")
            del m
            gc.collect()
    log("ablation complete")


if __name__ == "__main__":
    main()
