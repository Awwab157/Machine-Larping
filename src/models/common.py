"""Shared data loading, feature lists and metrics for all models."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "data" / "processed"
TAB = ROOT / "reports" / "tables"
MODELS = ROOT / "models"
POOR = 90.0

META = ["StationId", "City", "Datetime", "split", "row_id", "known_station"]
TARGETS = ["y_pm25_t24", "y_poor_t24"]


def feature_lists(columns) -> tuple[list[str], list[str]]:
    """(main features known at t, ablation-only fc_ features)."""
    fc = [c for c in columns if c.startswith("fc_")]
    main = [c for c in columns if c not in META and c not in TARGETS and c not in fc]
    return main, fc


CALENDAR = {"hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos", "month", "is_weekend",
            "is_holiday", "days_to_diwali", "covid_stringency"}


def feature_group(c: str) -> str:
    """Feature group used by the ablation (Analysis A) and grouped SHAP (Analysis F)."""
    if c.startswith(("miss_", "censored_")):
        return "missing / censor flags"
    if c.startswith("city_"):  # before the _rollmean24 rule: city_nb_PM25_rollmean24 is a neighbour feature
        return "city neighbours"
    if c.startswith("PM25_"):
        return "PM2.5 history"
    if "_lag" in c or c.endswith("_rollmean24"):
        return "other pollutant history"
    if c.startswith("w_"):
        return "weather (at t)"
    if c.startswith("fire_"):
        return "fires"
    if c in CALENDAR:
        return "calendar"
    if c in ("lat", "lon", "station_profile_PM25", "profile_level"):
        return "location & profile"
    return "current pollutants"


def load(name: str) -> pd.DataFrame:
    """name: 'train' (the 2.5 lakh sample), 'val' or 'test'."""
    f = {"train": "train_sample.parquet", "val": "val.parquet", "test": "test.parquet"}[name]
    df = pd.read_parquet(P / f)
    if "known_station" not in df.columns:
        df["known_station"] = 1
    return df


def reg_metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = p - y
    q95, q99 = np.quantile(y, 0.95), np.quantile(y, 0.99)
    top5, top1 = y >= q95, y >= q99
    return {
        "MAE": np.abs(err).mean(),
        "RMSE": np.sqrt((err ** 2).mean()),
        "R2": 1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum(),
        "bias": err.mean(),
        "MAE_top5%": np.abs(err[top5]).mean(),
        "MAE_top1%": np.abs(err[top1]).mean(),
        "n": len(y),
    }


def cls_metrics(y_bin, score, pred) -> dict:
    y_bin = np.asarray(y_bin).astype(int)
    return {
        "precision": precision_score(y_bin, pred, zero_division=0),
        "recall": recall_score(y_bin, pred, zero_division=0),
        "F1": f1_score(y_bin, pred, zero_division=0),
        "PR_AUC": average_precision_score(y_bin, score),
        "base_rate": y_bin.mean(),
        "n": len(y_bin),
    }


class TrainMedianImputer:
    """Fills remaining NaNs with training medians (for models that cannot take NaN, D10)."""

    def fit(self, X: pd.DataFrame):
        self.med = X.median(numeric_only=True).fillna(0.0)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return X.fillna(self.med).to_numpy(dtype=np.float32)


def predict_chunked(model, X, chunk=200_000, proba=False):
    out = []
    for i in range(0, len(X), chunk):
        part = X[i:i + chunk]
        out.append(model.predict_proba(part)[:, 1] if proba else model.predict(part))
    return np.concatenate(out)
