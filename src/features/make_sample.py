"""Stratified training sample (D14): ~2.5 lakh rows from the training period only.

Strata = station x year x month. Each stratum is sampled at the same fraction, so the sample keeps
the training set's mix of stations, years and seasons. Stations with few training rows are topped up
to a minimum so that none is lost. Validation and test are NOT sampled.

Output: data/processed/train_sample.parquet (all non-weather + weather columns for the sampled rows)
        reports/tables/sample_vs_population.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "data" / "processed"
TAB = ROOT / "reports" / "tables"
TARGET_N, MIN_PER_STATION, SEED = 250_000, 500, 42


def main() -> None:
    keys = pd.read_parquet(P / "features_noweather.parquet", columns=["StationId", "Datetime", "split", "y_pm25_t24", "y_poor_t24"])
    tr = keys[keys.split == "train"].copy()
    tr["year"], tr["month"] = tr.Datetime.dt.year, tr.Datetime.dt.month
    frac = TARGET_N / len(tr)
    rng = np.random.default_rng(SEED)

    picked = []
    for _, g in tr.groupby(["StationId", "year", "month"]):
        k = int(round(len(g) * frac))
        if k:
            picked.append(rng.choice(g.index.to_numpy(), size=k, replace=False))
    idx = pd.Index(np.concatenate(picked))
    # top up small stations
    for sid, g in tr.groupby("StationId"):
        have = idx.intersection(g.index)
        need = min(MIN_PER_STATION, len(g)) - len(have)
        if need > 0:
            extra = rng.choice(g.index.difference(have).to_numpy(), size=need, replace=False)
            idx = idx.append(pd.Index(extra))
    idx = idx.sort_values()

    # materialise the sample with all columns (row positions are shared by both feature files)
    nw = pd.read_parquet(P / "features_noweather.parquet").iloc[idx]
    wx = pd.read_parquet(P / "features_weather.parquet").iloc[idx]
    assert (nw.StationId.values == wx.StationId.values).all() and (nw.Datetime.values == wx.Datetime.values).all()
    sample = pd.concat([nw.reset_index(drop=True), wx.drop(columns=["StationId", "Datetime"]).reset_index(drop=True)], axis=1)
    sample["row_id"] = idx.to_numpy()
    sample.to_parquet(P / "train_sample.parquet", index=False)

    s = tr.loc[idx]
    comp = pd.DataFrame({
        "population (train)": [len(tr), tr.StationId.nunique(), tr.year.nunique(), tr.y_pm25_t24.mean(), tr.y_pm25_t24.median(),
                               tr.y_pm25_t24.quantile(0.99), tr.y_poor_t24.mean()],
        "sample": [len(s), s.StationId.nunique(), s.year.nunique(), s.y_pm25_t24.mean(), s.y_pm25_t24.median(),
                   s.y_pm25_t24.quantile(0.99), s.y_poor_t24.mean()],
    }, index=["rows", "stations", "years", "target mean", "target median", "target 99th pct", "share Poor or worse"]).round(3)
    yr = pd.concat([tr.year.value_counts(normalize=True).rename("population share"),
                    s.year.value_counts(normalize=True).rename("sample share")], axis=1).sort_index().round(3)
    mo = pd.concat([tr.month.value_counts(normalize=True).rename("population share"),
                    s.month.value_counts(normalize=True).rename("sample share")], axis=1).sort_index().round(3)
    st = pd.concat([tr.StationId.value_counts(normalize=True), s.StationId.value_counts(normalize=True)], axis=1)
    TAB.mkdir(parents=True, exist_ok=True)
    comp.to_csv(TAB / "sample_vs_population.csv")
    print(f"Wrote {P / 'train_sample.parquet'}: {len(sample):,} rows x {sample.shape[1]} columns (fraction {frac:.3f})\n")
    print(comp.to_string(), "\n")
    print("by year:\n" + yr.to_string(), "\n")
    print("by month:\n" + mo.T.to_string(), "\n")
    print(f"station shares: max abs difference {(st.iloc[:, 0] - st.iloc[:, 1]).abs().max():.4f}")


if __name__ == "__main__":
    main()
