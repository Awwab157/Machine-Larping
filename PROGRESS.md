# Project progress and handoff

_Last updated: 2026-11-30, 02:30 IST._

Read this first when resuming. The decisions and their reasons are in [DECISIONS.md](DECISIONS.md) (D1–D14, D11a), and the data sources are in [DATA_SOURCES.md](DATA_SOURCES.md).

## Done

| Step | Output | How to reproduce |
|---|---|---|
| Data download: CPCB, FIRMS, calendar, station coordinates | `data/raw/cpcb`, `data/raw/firms`, `data/external` | `src/data/download_cpcb.py`, `download_firms.py`, `build_calendar.py`, `geocode_stations.py` |
| ERA5 weather download | **Incomplete: 133 of 252 files.** See "First thing tomorrow" below. | `src/data/download_era5.py` |
| EDA | `notebooks/02_eda.ipynb`, figures in `reports/figures/eda` | Run the notebook |
| Fault cleaning (D7, D8) | `data/interim/station_hour_clean.parquet`, `cleaning_audit.csv` | `src/data/clean.py` |
| Imputation experiment (D9, D11) | `notebooks/03_cleaning.ipynb` | Run the notebook |
| Non-weather features: 91 features, 1,931,503 rows | `data/processed/features_noweather.parquet` | `src/features/build_features.py` |
| Leakage checks: 13/13 pass | | `.venv\Scripts\python.exe tests\test_leakage.py` |

## First thing tomorrow

1. Restart the ERA5 download once Open-Meteo's daily quota has reset, which happens at **05:30 IST**. It skips the files already downloaded and takes about 46 minutes:
   ```powershell
   .venv\Scripts\python.exe -u src\data\download_era5.py *>> data\raw\era5_download.log
   ```
2. Track it with:
   ```powershell
   .venv\Scripts\python.exe src\data\era5_progress.py --watch
   ```
3. When it shows 252/252, tell Claude to "continue from PROGRESS.md".

## Next steps (Claude)

1. Run `notebooks/01_data_acquisition.ipynb`. It checks that weather covers at least 99% of station-hours.
2. Add weather features: 16 strict features (known at *t*) and 12 "perfect forecast" features at *t+24* for the ablation (D6). Add the upwind-weighted fire count. Extend `tests/test_leakage.py` to cover them.
3. Draw a stratified sample of about 2.5 lakh rows from the training period only (station × year × month), and keep validation and test complete (D14).
4. Benchmark the models: persistence and seasonal baselines; Decision Tree, Random Forest, AdaBoost, Gradient Boosting (sklearn) and XGBoost (D10), each with and without PCA (PCA fitted on training data only). Run PM2.5 regression and the "Poor or worse" (PM2.5 > 90) classifier, both derived from the regression and as a direct classifier. Report MAE, RMSE, R² and top-percentile error, plus precision, recall, F1 and PR-AUC.
5. Feature selection: drop features correlated above 0.95 with another feature, then rank by permutation importance on the validation set, then compare all features, the selected subset and PCA.
6. Run the three extra analyses, once the user has chosen them.
7. Build the Streamlit UI.
8. Write a viva guide, and slides or a report if needed.

## Open questions for the user (ask before acting)

- [ ] **32 stations have no training data** (they started in 2019–2020: most of Mumbai, Kolkata and Patna). How should they be scored: as part of the main test, or reported separately as "new stations"?
- [ ] **Which three extra analyses?** The suggestion is A (ablation), E (error analysis) and F (explainability).
- [ ] **Gradient Boosting:** plain sklearn `GradientBoostingRegressor` (slow) or `HistGradientBoostingRegressor` (fast, handles missing values)?
- [ ] **Tuning budget** for each model.
- [ ] **Deliverables:** slides, a report, or both? Is there a course template?
- [ ] Is the 2–3 lakh limit for training only (current plan) or for the whole dataset?

## Environment notes

- Python 3.13 venv in `.venv`. Install with `pip install -r requirements.txt`.
- **Run Python from PowerShell, not Bash.** In the Bash tool, Windows Application Control blocks pandas DLLs.
- The Kaggle token is in `C:\Users\ghole\.kaggle\access_token`. Never print it.
- Notebook execution helpers (`build_*_nb.py`, `run_nb.py`) were in the session scratchpad and may be gone. The notebooks in `notebooks/` are the source of truth.
