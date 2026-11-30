# Data Sources

This project forecasts hourly air quality at Indian monitoring stations. The table lists every dataset used: where it came from, how it was aligned to the station-hour rows, and its licence and quality caveats. Every file can be re-created with the scripts in `src/data/`.

| # | Source | Provider (origin) | Files | Script | Licence |
|---|---|---|---|---|---|
| 1 | Air Quality Data in India (2015–2020) | CPCB CAAQMS portal, compiled on Kaggle (`rohanrao/air-quality-data-in-india`) | `data/raw/cpcb/*.csv` | `download_cpcb.py` | CC0-1.0 |
| 2 | Station coordinates | OpenStreetMap Nominatim geocoding of CPCB station names | `data/external/stations_geo.csv` | `geocode_stations.py` | ODbL (OpenStreetMap) |
| 3 | ERA5 hourly reanalysis | ECMWF / Copernicus C3S, served by the Open-Meteo Historical Weather API | `data/raw/era5/<cell>/<year>.parquet`, `station_cells.csv` | `download_era5.py` | Copernicus licence; Open-Meteo CC BY 4.0 |
| 4 | Active-fire detections (MODIS C6.1) | NASA FIRMS | `data/raw/firms/modis_<year>_India.csv` | `download_firms.py` | NASA open data |
| 5 | Holidays, festivals, COVID-19 phases | `holidays` Python package; Ministry of Home Affairs lockdown orders | `data/external/calendar_india_2014_2020.csv` | `build_calendar.py` | MIT (package); public orders |

## 1. CPCB pollution data (primary)
- **Content:** `station_hour.csv` has 2,589,083 rows from 110 stations in 26 cities and 21 states, covering 2015-01-01 01:00 to 2020-07-01 00:00 IST. Its 16 columns are StationId, Datetime, PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3, Benzene, Toluene, Xylene, AQI and AQI_Bucket. Gases are in µg/m³, except CO in mg/m³. `stations.csv` gives each station's name, city, state and status (230 stations, of which 110 have hourly data).
- **Why this source:** it comes from a national regulator's monitoring network, the brief names it, and it has 25 times the 100k-row minimum.
- **Caveats:**
  - Missingness is heavy and not random. Xylene is 80% missing, NH3 48%, PM10 43%, SO2 and O3 about 28%, and PM2.5 25%.
  - Coverage grows sharply over time (177k rows in 2015 against 777k in 2019), because many stations only joined in 2018–2019.
  - `AQI` and `AQI_Bucket` are computed from same-time pollutant readings. They are target-derived and must never be used as features.
  - The data ends in July 2020 and includes the COVID-19 lockdown, which is a real distribution shift.

## 2. Station coordinates
- `stations.csv` has no lat/lon. Each station's locality (the name with its agency suffix such as "- DPCC" removed) was geocoded together with its city. A match was accepted only if it lies within 40 km of the city centroid.
- **Result:** 84 stations were located individually. 26 fell back to their city centroid (column `geo_source`); these are mostly in Chennai, Gurugram, Patna and Hyderabad, plus single-station towns.
- **Effect on joins:** weather is taken from a ~28 km ERA5 grid cell, so a city-centroid fallback usually maps to the same or a neighbouring cell. The effect on weather features is small. Fire-distance features carry an error of up to a few kilometres, which is negligible against the 100/300 km radii.
- **Refinement:** add verified coordinates to `data/external/station_overrides.csv` (`StationId,lat,lon`) and re-run the script.

## 3. ERA5 meteorology
- **Variables (hourly, UTC):** temperature_2m, relative_humidity_2m, dew_point_2m, surface_pressure, precipitation, wind_speed_10m, wind_direction_10m, wind_gusts_10m, cloud_cover, shortwave_radiation, boundary_layer_height and et0_fao_evapotranspiration.
- **Spatial alignment:** each station maps to its nearest 0.25° ERA5 grid cell (`station_cells.csv`). The 110 stations fall in 36 unique cells, and Delhi's 38 stations share a handful of them, so stations in the same cell get identical weather.
- **Temporal alignment:** CPCB timestamps are IST (UTC+5:30), so each CPCB hour falls at :30 past a UTC hour. The strict weather features use the **latest ERA5 hour at or before t** (`floor(t_utc)`). Averaging the two neighbouring hours would use an hour 30 minutes after t, which is leakage. The 24 h aggregates end at that hour. The data starts on 2014-12-20 so that lagged weather is available from the first CPCB row.
- **Leakage caveat:** ERA5 is a reanalysis, which is effectively observed weather. Using weather at the target time gives a "perfect weather forecast" (nowcast) setup. Our choice between that and lagged weather only is set out in the leakage audit.

## 4. NASA FIRMS active fires
- **Data:** MODIS Collection 6.1 detections over India for 2014–2020, about 68k–91k per year. Each row has a location, date and time (UTC), confidence, FRP (fire radiative power, in MW) and day/night flag.
- **Features:** counts of detections (confidence of at least 30) within 100 km and 300 km of the station (haversine distance), and the summed FRP within 300 km, over trailing 24 h and 72 h windows that end 3 h before t: (t-27 h, t-3 h] for 24 h. The 3 h gap allows for FIRMS publication latency. `fire_upwind300_24h` weights each fire by the cosine of the angle between the wind direction (at the fire hour) and the fire's bearing from the station, clipped at 0.
- **Sanity check:** within 300 km of Delhi, 68% of all detections fall in October–November, matching post-monsoon stubble burning in Punjab and Haryana. A secondary peak in April–May comes from wheat-residue burning.
- **Caveats:** MODIS misses small and cloud-covered fires, and it observes only at fixed satellite overpass times (about 10:30 and 13:30 local). The counts are an index of fire activity, not of emissions.

## 5. Calendar context
- **Holidays:** national holidays and major festivals come from the `holidays` package. The Diwali, Holi and Dussehra dates for 2015–2020 were checked by hand.
- **Features:** `days_to_diwali` is a signed count of days to the nearest Diwali, to capture the firecracker spike. `covid_phase` and `covid_stringency` encode the Janata curfew (22 Mar 2020), lockdowns 1–4 (25 Mar–31 May 2020) and Unlocks 1–2.
- **Caveat:** state-level festivals and regional holidays are not included.

## Join keys

| Data | Joined to `station_hour` on | Method |
|---|---|---|
| stations, stations_geo | `StationId` | exact key match |
| ERA5 | `StationId` → `cell_id`, then time | IST→UTC conversion, latest ERA5 hour at or before t |
| FIRMS | `StationId` + hour | hourly counts by distance, trailing windows ending 3 h before t |
| Calendar | date (IST) | exact key match |
