"""Build data/external/calendar_india_2014_2020.csv: one row per date with holiday/festival/lockdown context.

Sources:
  - Python `holidays` package (India national + major festival dates; cross-checked by hand
    for Diwali, Holi and Dussehra 2015-2020).
  - COVID-19 lockdown phases: Ministry of Home Affairs (Govt. of India) orders, 2020.
"""
from pathlib import Path

import holidays
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "external" / "calendar_india_2014_2020.csv"

COVID_PHASES = [  # (start, end inclusive, label, stringency 0-4)
    ("2020-03-22", "2020-03-22", "janata_curfew", 3),
    ("2020-03-25", "2020-04-14", "lockdown_1", 4),
    ("2020-04-15", "2020-05-03", "lockdown_2", 4),
    ("2020-05-04", "2020-05-17", "lockdown_3", 3),
    ("2020-05-18", "2020-05-31", "lockdown_4", 2),
    ("2020-06-01", "2020-06-30", "unlock_1", 1),
    ("2020-07-01", "2020-07-31", "unlock_2", 1),
]


def main() -> None:
    days = pd.DataFrame({"date": pd.date_range("2014-12-01", "2020-07-31", freq="D")})
    hol = holidays.India(years=range(2014, 2021))
    days["holiday_name"] = days.date.dt.date.map(lambda d: hol.get(d, ""))
    days["is_holiday"] = (days.holiday_name != "").astype(int)
    days["is_diwali"] = days.holiday_name.str.contains("Diwali").astype(int)
    days["is_holi"] = days.holiday_name.str.contains("Holi").astype(int)
    days["is_dussehra"] = days.holiday_name.str.contains("Dussehra").astype(int)

    # signed days to the nearest Diwali (negative = before), the main firecracker spike
    # take Diwalis from a wider window so dates near the table edges see the true nearest one
    wide = holidays.India(years=range(2013, 2022))
    diwalis = pd.to_datetime([d for d, n in wide.items() if "Diwali" in n]).to_numpy()
    deltas = (days.date.to_numpy()[:, None] - diwalis[None, :]).astype("timedelta64[D]").astype(int)
    days["days_to_diwali"] = deltas[range(len(days)), abs(deltas).argmin(axis=1)]

    days["covid_phase"] = "none"
    days["covid_stringency"] = 0
    for start, end, label, s in COVID_PHASES:
        m = days.date.between(start, end)
        days.loc[m, "covid_phase"] = label
        days.loc[m, "covid_stringency"] = s

    OUT.parent.mkdir(parents=True, exist_ok=True)
    days.to_csv(OUT, index=False)
    print(f"Wrote {OUT}: {len(days)} days, {days.is_holiday.sum()} holidays, "
          f"{days.is_diwali.sum()} Diwalis, {(days.covid_stringency > 0).sum()} COVID-phase days")


if __name__ == "__main__":
    main()
