"""Fault cleaning of the CPCB hourly table (decisions D7, D8 in DECISIONS.md).

Rules, applied in this order, each recorded in a per-rule audit table:
  1. implausible   CO > 50 mg/m3, O3 > 500 ug/m3                      -> missing
  2. pm_order      PM10 where PM2.5 > PM10 (PM2.5 is a subset of PM10)  -> PM10 missing
  3. flatline      runs of >= 24 identical consecutive hourly values      -> missing
  4. spike         PM2.5/PM10 hours > 3x both neighbours and > 100 above  -> missing
Values at the instrument ceiling are KEPT and flagged (censored_*), because genuine
episodes (e.g. Diwali) reach the ceiling. Xylene is dropped. Nothing is imputed here.

Output: data/interim/station_hour_clean.parquet, data/interim/cleaning_audit.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "cpcb"
OUT = ROOT / "data" / "interim"

POLL = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene"]
DROP = ["Xylene"]
IMPLAUSIBLE = {"CO": 50.0, "O3": 500.0}
FLAT_MIN_HOURS = 24
SPIKE_COLS, SPIKE_RATIO, SPIKE_JUMP = ["PM2.5", "PM10"], 3.0, 100.0
CEILING = {"PM2.5": 999.0, "PM10": 999.0, "NO": 499.9, "NOx": 499.9, "SO2": 199.9}


def load() -> pd.DataFrame:
    h = pd.read_csv(RAW / "station_hour.csv", parse_dates=["Datetime"], dtype={"AQI_Bucket": "string"}, low_memory=False)
    return h.drop(columns=DROP).sort_values(["StationId", "Datetime"]).reset_index(drop=True)


def flat_run_length(df: pd.DataFrame, col: str) -> pd.Series:
    s, sid = df[col], df["StationId"]
    new = (s != s.shift()) | (sid != sid.shift()) | s.isna()
    rid = new.cumsum()
    return rid.map(rid.value_counts()).where(s.notna(), 0)


def isolated_spikes(df: pd.DataFrame, col: str) -> pd.Series:
    s = df[col]
    prev = s.shift().where(df.StationId.eq(df.StationId.shift()))
    nxt = s.shift(-1).where(df.StationId.eq(df.StationId.shift(-1)))
    nb = pd.concat([prev, nxt], axis=1).max(axis=1)
    return (s > SPIKE_RATIO * nb) & (s - nb > SPIKE_JUMP) & prev.notna() & nxt.notna()


def clean(h: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    h = h.copy()
    audit = []

    def drop(rule, col, mask):
        mask = mask & h[col].notna()
        audit.append({"rule": rule, "pollutant": col, "values_set_missing": int(mask.sum()),
                      "share_of_reported": round(mask.sum() / max(h[col].notna().sum(), 1), 5)})
        h.loc[mask, col] = np.nan

    for col, cap in IMPLAUSIBLE.items():
        drop("implausible", col, h[col] > cap)
    drop("pm_order", "PM10", h["PM2.5"] > h["PM10"])
    for col in POLL:
        drop("flatline", col, flat_run_length(h, col) >= FLAT_MIN_HOURS)
    for col in SPIKE_COLS:
        drop("spike", col, isolated_spikes(h, col))
    for col, ceil in CEILING.items():
        h[f"censored_{col}"] = (h[col] >= ceil).astype("int8")
        audit.append({"rule": "censored (kept, flagged)", "pollutant": col,
                      "values_set_missing": 0, "share_of_reported": round(h[f"censored_{col}"].sum() / max(h[col].notna().sum(), 1), 5),
                      "flagged": int(h[f"censored_{col}"].sum())})
    return h, pd.DataFrame(audit)


def main() -> None:
    raw = load()
    before = raw[POLL].notna().sum()
    clean_df, audit = clean(raw)
    after = clean_df[POLL].notna().sum()
    OUT.mkdir(parents=True, exist_ok=True)
    clean_df.to_parquet(OUT / "station_hour_clean.parquet", index=False)
    audit.to_csv(OUT / "cleaning_audit.csv", index=False)
    summary = pd.DataFrame({"reported_before": before, "reported_after": after, "removed": before - after})
    summary["removed_%"] = (summary.removed / summary.reported_before * 100).round(3)
    print(audit.to_string(index=False))
    print("\n" + summary.to_string())
    print(f"\nWrote {OUT / 'station_hour_clean.parquet'} ({len(clean_df):,} rows, {clean_df.shape[1]} columns)")


if __name__ == "__main__":
    main()
