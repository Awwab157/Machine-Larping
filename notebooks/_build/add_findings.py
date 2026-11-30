import sys
import nbformat as nbf

FINDINGS = r"""
## Key findings

**Structure**
- 2,589,083 station-hours from 110 stations in 26 cities (21 states), from 2015-01-01 to 2020-07-01 IST. The data is strictly hourly: there are no duplicates and the timestamp grid is 100% complete per station. Gaps appear as empty values, not as missing rows.
- The network grew over time: 25 stations in 2015, and 52 more were added in 2018–2019. Delhi alone holds **42% of all rows** (38 stations). Several cities (Kochi, Ernakulam, Aizawl, Bhopal) have less than a year of data.
- 10.4% of rows have no pollutant reading at all.

**Faulty readings** (to be treated in cleaning, without deleting genuine episodes)
- **Instrument ceilings:** PM2.5 and PM10 max out at exactly 1000, NO and NOx at 500, and SO2 at 200. Values at the ceiling are censored, not true concentrations.
- **CO stuck at 0.0:** 146,805 hours sit in flat runs of at least 24 h, the longest lasting 2,513 h (about 3.5 months). That is a dead sensor, not clean air.
- **Implausible values:** 2,978 hours of CO above 50 mg/m³ and 2,562 hours of O3 above 500 µg/m³. PM2.5 exceeds PM10 in 0.63% of the rows where both are present, which is physically impossible.
- **Isolated spikes:** 618 PM2.5 hours (0.02%) are more than 3 times both neighbouring hours. Some stations show repeated jumps to about 1000, which is a fault pattern. Diwali peaks, by contrast, rise and decay over many hours, so a neighbour-based rule separates the two.
- **Never-reporting stations:** 79 of 110 stations never report Xylene, and 27 never report NH3 or Toluene. Only 3 never report PM2.5.

**Missingness is not random**
- PM2.5 is 25% missing overall. It is worst in monsoon months (about 30% in Jul–Sep) and lowest in November (18%). Missingness barely varies by hour of day.
- Missingness is higher in clean conditions, not dirty ones. PM2.5 is missing in 13% of the cleanest PM10 decile but only 3% of the dirtiest, and the hour before a gap is cleaner than average (median 37 against 53). So simply dropping missing rows over-represents polluted periods.
- **74% of missing PM2.5 hours sit in gaps longer than 7 days.** These are outages, and interpolation must not bridge them. Gaps of 6 h or less account for only 6% of missing hours.

**Temporal patterns**
- There is a strong seasonal cycle. In Delhi and Lucknow, PM2.5 is 3–4 times higher in Nov–Jan than in Jul–Aug, while southern and coastal cities (Bengaluru, Chennai, Mumbai) stay low all year.
- The diurnal cycle has PM2.5 peaking at night and in the morning, when the boundary layer is shallow, and dipping in the afternoon. O3 peaks around 14:00 because it is formed photochemically. Day-of-week effects are small (about ±3%).
- **Diwali** produces a sharp night-time spike every year. The **COVID-19 lockdown** of 25 Mar 2020 cut Delhi PM2.5 by about 40–50% against 2019. This is a genuine distribution shift inside the test-period candidates.

**Spatial dependence**
- Stations in the same city are highly correlated: the median correlation of daily PM2.5 is **0.91**, against 0.52 between cities. A random row split would therefore leak information across stations.

**Target candidates**
- PM2.5 is heavily right-skewed (skewness 3.3, falling to −0.2 after a log transform), so a log target or a robust loss is worth considering.
- **The AQI is a 24-hour rolling quantity.** Its lag-1 h autocorrelation is 0.996, and it changes by a median of 0.8% per hour. As a short-horizon target it is nearly trivial for persistence, and it is a deterministic function of the pollutants.
- About 33% of AQI hours are "Poor or worse" (AQI > 200), but this ranges from 0% (Coimbatore) to more than 85% (Delhi winter).
- **Persistence baseline for hourly PM2.5:** R² is 0.87 at 1 h, 0.63 at 3 h, 0.25 at 12 h, and 0.44 at 24 h, where the diurnal cycle repeats. A day-ahead daily mean has R² 0.71 but only about 85k station-days, which is below the 100k-row minimum.

**Pollutant redundancy**
- NO, NO2 and NOx are strongly inter-correlated, and so are PM2.5 and PM10. Expect PCA and feature selection to compress these groups.
"""

nb = nbf.read(sys.argv[1], as_version=4)
nb.cells = [c for c in nb.cells if not (c.cell_type == "markdown" and c.source.startswith("## Key findings"))]
nb.cells.append(nbf.v4.new_markdown_cell(FINDINGS.strip()))
nbf.write(nb, sys.argv[1])
print("findings appended")
