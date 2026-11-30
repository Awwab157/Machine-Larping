"""Model benchmark (brief section 2; decisions D4-D6, D10, D12-D18).

Target: PM2.5 at t+24 h (regression) and "Poor or worse" = PM2.5 > 90 (classification).
Models: persistence + seasonal baselines; Decision Tree, Random Forest, AdaBoost,
HistGradientBoosting, XGBoost. Each: random search (15 configs) on a 1-lakh subsample scored on
validation RMSE -> refit on the 2.5 lakh training sample -> evaluate on validation, test (known
stations) and test (new stations). Classification two ways: derived (regression > 90) and a direct
classifier with the same hyperparameters. PCA (fit on training only, 95% variance) variant of every model.

Outputs: reports/tables/benchmark_*.csv, reports/tables/tuning_results.csv, reports/tables/pca_variance.csv,
         reports/predictions/test_predictions.parquet, models/*.joblib
Run:     .venv\\Scripts\\python.exe -u src\\models\\benchmark.py
"""
import gc
import io
import random
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (MODELS, POOR, ROOT, TAB, TrainMedianImputer, cls_metrics, feature_lists, load,  # noqa: E402
                    predict_chunked, reg_metrics)

N_CONFIGS, SEARCH_N, JOBS, SEED = 15, 100_000, 6, 0
SEARCH_N_MODEL = {"AdaBoost": 30_000}  # sequential boosting is ~10x slower per row; tuned on a smaller subsample (D18a)
NATIVE_NAN = {"HistGradientBoosting", "XGBoost"}
R = random.Random(SEED)

SPACES = {
    "DecisionTree": lambda: dict(max_depth=R.randint(6, 20), min_samples_leaf=R.choice([5, 10, 20, 50, 100, 200]),
                                 max_features=R.choice([None, 0.5, 0.8])),
    "RandomForest": lambda: dict(n_estimators=R.choice([100, 150]), max_depth=R.choice([12, 16, 20, 25]),
                                 min_samples_leaf=R.choice([10, 20, 50]), max_features=R.choice([0.3, 0.5, "sqrt"]),
                                 max_samples=R.choice([0.3, 0.5, 0.7])),
    "AdaBoost": lambda: dict(depth=R.randint(3, 8), n_estimators=R.choice([50, 100, 150]),
                             learning_rate=R.choice([0.01, 0.03, 0.1, 0.3, 1.0]), loss=R.choice(["linear", "square"])),
    "HistGradientBoosting": lambda: dict(max_iter=R.choice([200, 400, 600, 800]), learning_rate=R.choice([0.03, 0.05, 0.1, 0.2]),
                                         max_leaf_nodes=R.choice([15, 31, 63, 127]), min_samples_leaf=R.choice([20, 50, 100, 200]),
                                         l2_regularization=R.choice([0.0, 0.1, 1.0])),
    "XGBoost": lambda: dict(n_estimators=R.choice([200, 400, 600, 800]), learning_rate=R.choice([0.03, 0.05, 0.1, 0.2]),
                            max_depth=R.randint(4, 10), subsample=R.choice([0.6, 0.8, 1.0]),
                            colsample_bytree=R.choice([0.5, 0.7, 1.0]), min_child_weight=R.choice([1, 5, 10, 20])),
}


def make(name: str, p: dict, task: str):
    reg = task == "reg"
    if name == "DecisionTree":
        return (DecisionTreeRegressor if reg else DecisionTreeClassifier)(**p, random_state=SEED)
    if name == "RandomForest":
        return (RandomForestRegressor if reg else RandomForestClassifier)(**p, n_jobs=JOBS, random_state=SEED)
    if name == "AdaBoost":
        if reg:
            return AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=p["depth"]), n_estimators=p["n_estimators"],
                                     learning_rate=p["learning_rate"], loss=p["loss"], random_state=SEED)
        return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=p["depth"]), n_estimators=p["n_estimators"],
                                  learning_rate=p["learning_rate"], random_state=SEED)
    if name == "HistGradientBoosting":
        return (HistGradientBoostingRegressor if reg else HistGradientBoostingClassifier)(**p, early_stopping=False, random_state=SEED)
    if name == "XGBoost":
        extra = {} if reg else {"eval_metric": "aucpr"}
        return (XGBRegressor if reg else XGBClassifier)(**p, tree_method="hist", n_jobs=JOBS, random_state=SEED, **extra)
    raise ValueError(name)


def size_mb(model) -> float:
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.getbuffer().nbytes / 1e6


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    global TAB, MODELS, N_CONFIGS, SEARCH_N
    smoke = "--smoke" in sys.argv  # tiny run to catch bugs before the long run; writes to a separate folder
    pred_dir = ROOT / "reports" / "predictions"
    if smoke:
        TAB = MODELS = pred_dir = ROOT / "reports" / "smoke"
        N_CONFIGS, SEARCH_N = 2, 3_000
    TAB.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- data ----------------
    tr = load("train")
    if smoke:
        tr = tr.sample(10_000, random_state=SEED)
    feats, _ = feature_lists(tr.columns)
    log(f"{len(feats)} features")
    imp = TrainMedianImputer().fit(tr[feats])

    def arrays(df):
        return {"raw": df[feats].to_numpy(np.float32), "imp": imp.transform(df[feats]),
                "y": df.y_pm25_t24.to_numpy(float), "yb": df.y_poor_t24.to_numpy(int),
                "pm_now": df.PM25.to_numpy(float), "profile": df.station_profile_PM25.to_numpy(float),
                "known": df.known_station.to_numpy(int)}

    D = {"train": arrays(tr)}
    meta_test = None
    for s in ("val", "test"):
        df = load(s)
        if smoke:
            df = df.sample(8_000, random_state=SEED)
        D[s] = arrays(df)
        if s == "test":
            meta_test = df[["StationId", "City", "Datetime", "known_station", "y_pm25_t24", "y_poor_t24"]].reset_index(drop=True)
        del df
        gc.collect()
    del tr
    gc.collect()
    global_median = float(np.median(D["train"]["y"]))
    log(f"train {len(D['train']['y']):,} | val {len(D['val']['y']):,} | test {len(D['test']['y']):,}")

    eval_sets = {"val": np.ones(len(D["val"]["y"]), bool), "test_known": D["test"]["known"] == 1, "test_new": D["test"]["known"] == 0}

    def evaluate(model_name, variant, preds_by_split, extra):
        """Regression metrics on each evaluation set."""
        rows = []
        for es, mask in eval_sets.items():
            split = "val" if es == "val" else "test"
            rows.append({"model": model_name, "variant": variant, "eval_set": es,
                         **reg_metrics(D[split]["y"][mask], preds_by_split[split][mask]), **extra})
        return rows

    reg_rows, cls_rows, tune_rows = [], [], []
    test_preds = meta_test.copy()

    # ---------------- baselines ----------------
    for split in ("val", "test"):
        d = D[split]
        seasonal = np.where(np.isnan(d["profile"]), global_median, d["profile"])
        d["persistence"] = np.where(np.isnan(d["pm_now"]), seasonal, d["pm_now"])
        d["seasonal"] = seasonal
    for b in ("persistence", "seasonal"):
        preds = {s: D[s][b] for s in ("val", "test")}
        reg_rows += evaluate(f"Baseline: {b}", "-", preds, {})
        for es, mask in eval_sets.items():
            split = "val" if es == "val" else "test"
            p = D[split][b][mask]
            cls_rows.append({"model": f"Baseline: {b}", "variant": "derived (pred > 90)", "eval_set": es,
                             **cls_metrics(D[split]["yb"][mask], p, (p > POOR).astype(int))})
        test_preds[f"pred_{b}"] = D["test"][b].astype(np.float32)
    log("baselines done")

    # ---------------- search + refit + evaluate ----------------
    rs = np.random.default_rng(SEED)
    sub = rs.choice(len(D["train"]["y"]), size=SEARCH_N, replace=False)
    best_params = {}
    for name in SPACES:
        xkey = "raw" if name in NATIVE_NAN else "imp"
        s_idx = sub[:min(SEARCH_N_MODEL.get(name, SEARCH_N), SEARCH_N)]
        Xs, ys = D["train"][xkey][s_idx], D["train"]["y"][s_idx]
        seen, best = set(), (np.inf, None)
        for i in range(N_CONFIGS):
            p = SPACES[name]()
            k = tuple(sorted(p.items(), key=lambda kv: kv[0]))
            if k in seen:
                continue
            seen.add(k)
            t0 = time.perf_counter()
            m = make(name, p, "reg").fit(Xs, ys)
            fit_s = time.perf_counter() - t0
            pv = predict_chunked(m, D["val"][xkey])
            rmse = float(np.sqrt(np.mean((pv - D["val"]["y"]) ** 2)))
            tune_rows.append({"model": name, "config": i, "params": str(p), "val_RMSE": rmse,
                              "val_MAE": float(np.mean(np.abs(pv - D["val"]["y"]))), "fit_s_on_1lakh": fit_s})
            if rmse < best[0]:
                best = (rmse, p)
            del m
        best_params[name] = best[1]
        log(f"{name}: best val RMSE {best[0]:.2f} with {best[1]}")
        pd.DataFrame(tune_rows).to_csv(TAB / "tuning_results.csv", index=False)

        # refit on the full training sample
        t0 = time.perf_counter()
        model = make(name, best[1], "reg").fit(D["train"][xkey], D["train"]["y"])
        train_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        preds = {s: predict_chunked(model, D[s][xkey]) for s in ("val", "test")}
        infer_ms = (time.perf_counter() - t0) / (len(D["val"]["y"]) + len(D["test"]["y"])) * 1e6
        extra = {"train_s": train_s, "infer_ms_per_1k": infer_ms, "size_MB": size_mb(model)}
        reg_rows += evaluate(name, "all features", preds, extra)
        for es, mask in eval_sets.items():
            split = "val" if es == "val" else "test"
            p = preds[split][mask]
            cls_rows.append({"model": name, "variant": "derived (pred > 90)", "eval_set": es,
                             **cls_metrics(D[split]["yb"][mask], p, (p > POOR).astype(int))})
        test_preds[f"pred_{name}"] = preds["test"].astype(np.float32)
        joblib.dump(model, MODELS / f"{name}_reg.joblib")
        del model
        gc.collect()

        # direct classifier with the same hyperparameters
        t0 = time.perf_counter()
        clf = make(name, best[1], "cls").fit(D["train"][xkey], D["train"]["yb"])
        c_train_s = time.perf_counter() - t0
        proba = {s: predict_chunked(clf, D[s][xkey], proba=True) for s in ("val", "test")}
        for es, mask in eval_sets.items():
            split = "val" if es == "val" else "test"
            pr = proba[split][mask]
            cls_rows.append({"model": name, "variant": "direct classifier (p > 0.5)", "eval_set": es,
                             **cls_metrics(D[split]["yb"][mask], pr, (pr > 0.5).astype(int)), "train_s": c_train_s})
        test_preds[f"proba_{name}"] = proba["test"].astype(np.float32)
        joblib.dump(clf, MODELS / f"{name}_cls.joblib")
        del clf
        gc.collect()
        pd.DataFrame(reg_rows).to_csv(TAB / "benchmark_regression.csv", index=False)
        pd.DataFrame(cls_rows).to_csv(TAB / "benchmark_classification.csv", index=False)
        test_preds.to_parquet(pred_dir / "test_predictions.parquet", index=False)
        log(f"{name}: refit {train_s:.0f}s, evaluated, classifier done")

    # ---------------- PCA variant ----------------
    scaler = StandardScaler().fit(D["train"]["imp"])
    pca = PCA(n_components=0.95, random_state=SEED).fit(scaler.transform(D["train"]["imp"]))
    full = PCA(random_state=SEED).fit(scaler.transform(D["train"]["imp"]))
    pd.DataFrame({"component": np.arange(1, len(full.explained_variance_ratio_) + 1),
                  "explained_variance_ratio": full.explained_variance_ratio_,
                  "cumulative": np.cumsum(full.explained_variance_ratio_)}).to_csv(TAB / "pca_variance.csv", index=False)
    joblib.dump({"imputer": imp, "scaler": scaler, "pca": pca, "features": feats}, MODELS / "preprocess_pca.joblib")
    log(f"PCA: {pca.n_components_} components explain {pca.explained_variance_ratio_.sum():.1%} of variance (from {len(feats)} features)")
    Z = {s: pca.transform(scaler.transform(D[s]["imp"])).astype(np.float32) for s in ("train", "val", "test")}
    for name in SPACES:
        t0 = time.perf_counter()
        model = make(name, best_params[name], "reg").fit(Z["train"], D["train"]["y"])
        train_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        preds = {s: predict_chunked(model, Z[s]) for s in ("val", "test")}
        infer_ms = (time.perf_counter() - t0) / (len(D["val"]["y"]) + len(D["test"]["y"])) * 1e6
        reg_rows += evaluate(name, f"PCA ({pca.n_components_} comps)", preds,
                             {"train_s": train_s, "infer_ms_per_1k": infer_ms, "size_MB": size_mb(model)})
        for es, mask in eval_sets.items():
            split = "val" if es == "val" else "test"
            p = preds[split][mask]
            cls_rows.append({"model": name, "variant": f"PCA derived (pred > 90)", "eval_set": es,
                             **cls_metrics(D[split]["yb"][mask], p, (p > POOR).astype(int))})
        del model
        gc.collect()
        pd.DataFrame(reg_rows).to_csv(TAB / "benchmark_regression.csv", index=False)
        pd.DataFrame(cls_rows).to_csv(TAB / "benchmark_classification.csv", index=False)
        log(f"PCA {name}: done")

    pd.Series(best_params).astype(str).to_csv(TAB / "best_params.csv", header=["params"])
    log("benchmark complete")


if __name__ == "__main__":
    main()
