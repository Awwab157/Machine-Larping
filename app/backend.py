"""Data access and live model inference for the Streamlit app (no Streamlit code here, so it can be tested).

The app never uses precomputed predictions: it reads the stored feature rows (built by the same
pipeline as training, src/features/*) and runs the saved models from models/*.joblib on them.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "models"))
from common import POOR, feature_group  # noqa: E402,F401  (TrainMedianImputer must be importable to unpickle)

P, TAB, MOD, FIGS = ROOT / "data" / "processed", ROOT / "reports" / "tables", ROOT / "models", ROOT / "reports" / "figures"
MODEL_NAMES = ["DecisionTree", "RandomForest", "AdaBoost", "HistGradientBoosting", "XGBoost"]
NATIVE_NAN = {"HistGradientBoosting", "XGBoost"}
SHAP_OK = ["DecisionTree", "RandomForest", "HistGradientBoosting", "XGBoost"]

# CPCB AQI breakpoints for PM2.5 (24 h average, µg/m³) and the colours CPCB uses for them
CATEGORIES = [(30, "Good", "#00B050"), (60, "Satisfactory", "#92D050"), (90, "Moderate", "#FFD700"),
              (120, "Poor", "#FF9900"), (250, "Very Poor", "#FF0000"), (np.inf, "Severe", "#A50021")]


def category(v: float) -> tuple[str, str]:
    if v is None or np.isnan(v):
        return "n/a", "#9a9a9a"
    for hi, name, col in CATEGORIES:
        if v <= hi:
            return name, col
    return CATEGORIES[-1][1:]


def load_models() -> dict:
    pre = joblib.load(MOD / "preprocess_pca.joblib")
    return {"reg": {m: joblib.load(MOD / f"{m}_reg.joblib") for m in MODEL_NAMES},
            "cls": {m: joblib.load(MOD / f"{m}_cls.joblib") for m in MODEL_NAMES},
            "imputer": pre["imputer"], "feats": pre["features"]}


def best_model() -> str:
    """Best model by VALIDATION RMSE (the test year is never used for selection)."""
    r = pd.read_csv(TAB / "benchmark_regression.csv")
    v = r[(r.eval_set == "val") & (r.variant == "all features")].set_index("model").RMSE
    return str(v.idxmin())


def stations() -> pd.DataFrame:
    geo = pd.read_csv(ROOT / "data" / "external" / "stations_geo.csv")
    t = ds.dataset([str(P / "val.parquet"), str(P / "test.parquet")], format="parquet").to_table(
        columns=["StationId", "known_station"]).to_pandas()
    have = t.groupby("StationId").agg(rows=("known_station", "size"), known=("known_station", "max")).reset_index()
    out = geo.merge(have, on="StationId")
    out["label"] = out.StationName.str.replace(r"\s+-\s+\w+$", "", regex=True) + np.where(out.known == 1, "", "  (new station)")
    return out.sort_values(["City", "StationName"]).reset_index(drop=True)


def _dataset():
    return ds.dataset([str(P / "val.parquet"), str(P / "test.parquet")], format="parquet")


def station_rows(sid: str) -> pd.DataFrame:
    df = _dataset().to_table(filter=ds.field("StationId") == sid).to_pandas()
    df["target_time"] = df.Datetime + pd.Timedelta(hours=24)
    return df.sort_values("Datetime").reset_index(drop=True)


def rows_at(t: pd.Timestamp) -> pd.DataFrame:
    """Feature rows of every station for one forecast-issue time t."""
    d = _dataset()
    typ = d.schema.field("Datetime").type
    df = d.to_table(filter=ds.field("Datetime") == pa.scalar(pd.Timestamp(t).to_datetime64(), type=typ)).to_pandas()
    df["target_time"] = df.Datetime + pd.Timedelta(hours=24)
    return df


def matrix(M: dict, df: pd.DataFrame, model: str) -> np.ndarray:
    X = df[M["feats"]]
    return X.to_numpy(np.float32) if model in NATIVE_NAN else M["imputer"].transform(X)


def predict(M: dict, df: pd.DataFrame) -> pd.DataFrame:
    """All five regressors + direct classifiers + the two baselines, run live on the feature rows."""
    out = pd.DataFrame(index=df.index)
    for m in MODEL_NAMES:
        X = matrix(M, df, m)
        out[f"pred_{m}"] = np.clip(M["reg"][m].predict(X), 0, None)
        out[f"proba_{m}"] = M["cls"][m].predict_proba(X)[:, 1]
    seasonal = df.station_profile_PM25.to_numpy(float)
    out["pred_seasonal"] = seasonal
    out["pred_persistence"] = np.where(np.isnan(df.PM25), seasonal, df.PM25)
    return out


def explain(M: dict, df_row: pd.DataFrame, model: str, explainer=None) -> tuple[pd.Series, float]:
    """Exact TreeSHAP contributions for one forecast. Returns (contributions by feature, base value)."""
    X = matrix(M, df_row, model)
    if model == "XGBoost":
        import xgboost as xgb
        c = M["reg"][model].get_booster().predict(xgb.DMatrix(X, missing=np.nan), pred_contribs=True)[0]
        return pd.Series(c[:-1], index=M["feats"]), float(c[-1])
    import shap
    ex = explainer or shap.TreeExplainer(M["reg"][model])
    sv = ex.shap_values(X, check_additivity=False)[0]
    return pd.Series(sv, index=M["feats"]), float(np.ravel(ex.expected_value)[0])


# What-if scenario levers: each maps to the strict weather / fire features it changes.
# By default the levers change the weather AT issue time only. The past-24 h averages are optional:
# Analysis F found that the boosters learned unphysical signs for w_blh_mean24 / w_wspd_mean24
# (redundant features; see reports/tables/physics_probe.csv), so scaling them makes calmer air *lower* the forecast.
LEVERS = {
    "blh": (["w_blh"], "scale"),
    "wind": (["w_wspd", "w_gust", "w_u", "w_v"], "scale"),
    "rain": (["w_rain_sum24"], "set"),
    "temp": (["w_temp", "w_dewpt"], "add"),
    "fires": (["fire_n100_24h", "fire_n300_24h", "fire_frp300_24h", "fire_n100_72h", "fire_n300_72h",
               "fire_frp300_72h", "fire_upwind300_24h"], "scale"),
}
PAST_LEVERS = {"blh": ["w_blh_mean24"], "wind": ["w_wspd_mean24"]}


def scenario(df_row: pd.DataFrame, blh=1.0, wind=1.0, rain=None, temp=0.0, fires=1.0, include_past=False) -> pd.DataFrame:
    s = df_row.copy()
    vals = {"blh": blh, "wind": wind, "rain": rain, "temp": temp, "fires": fires}
    for k, (cols, how) in LEVERS.items():
        v = vals[k]
        if v is None:
            continue
        if include_past:
            cols = cols + PAST_LEVERS.get(k, [])
        for c in cols:
            if how == "scale":
                s[c] = s[c] * v
            elif how == "add":
                s[c] = s[c] + v
            else:
                s[c] = v
    if rain is not None:
        s["w_rain"] = rain / 24.0
    return s
