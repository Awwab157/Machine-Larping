# Project progress and handoff

_Last updated: 2026-11-30, 13:30 IST._

Read this first when resuming. The decisions and their reasons are in [DECISIONS.md](DECISIONS.md) (D1–D19, D11a, D18a), and the data sources are in [DATA_SOURCES.md](DATA_SOURCES.md).

## Done

| Step | Output | How to reproduce |
|---|---|---|
| Data download: CPCB, FIRMS, calendar, station coordinates | `data/raw/cpcb`, `data/raw/firms`, `data/external` | `src/data/download_cpcb.py`, `download_firms.py`, `build_calendar.py`, `geocode_stations.py` |
| ERA5 weather download: 252/252 files, 100% coverage | `data/raw/era5` | `src/data/download_era5.py` (resumable, waits out the daily quota) |
| Acquisition checks | `notebooks/01_data_acquisition.ipynb` | Run the notebook |
| EDA | `notebooks/02_eda.ipynb`, figures in `reports/figures/eda` | Run the notebook |
| Fault cleaning (D7, D8) | `data/interim/station_hour_clean.parquet`, `cleaning_audit.csv` | `src/data/clean.py` |
| Imputation experiment (D9, D11) | `notebooks/03_cleaning.ipynb` | Run the notebook |
| Features: 110 main + 16 `fc_` (ablation only), 1,931,503 rows | `data/processed/features_noweather.parquet`, `features_weather.parquet` | `src/features/build_features.py`, `add_weather.py` |
| Training sample (250,298 rows) and val/test sets (309,300 / 769,368 rows) | `data/processed/train_sample.parquet`, `val.parquet`, `test.parquet` | `make_sample.py`, `make_eval_sets.py` |
| Leakage checks: 13/13 + 8/8 pass | | `tests/test_leakage.py`, `tests/test_weather.py` |
| **Benchmark** (rerun after fix D19): 5 models + PCA variants + 2 baselines; regression, derived and direct classification | `reports/tables/benchmark_*.csv`, `models/*.joblib`, `reports/predictions/test_predictions.parquet` | Everything from features to benchmark: `powershell -ExecutionPolicy Bypass -File src\run_pipeline.ps1 *> reports\logs\pipeline.log` (about 75 min) |
| Modelling notebook, **leakage audit table**, leave-one-city-out | `notebooks/04_modelling.ipynb`; `reports/tables/loco.csv` | `src/models/loco.py` (about 10 min) |
| **Analysis E**: error analysis | `notebooks/05_error_analysis.ipynb` | |
| **Analysis F**: SHAP, permutation importance, partial dependence, physical-sense check | `notebooks/07_explainability.ipynb`; `reports/tables/physics_probe.csv` | `src/models/physics_probe.py` |
| **Streamlit app**: forecast, early-warning map, what-if, SHAP explanation, model comparison | `app/app.py`, `app/backend.py` | `.venv\Scripts\streamlit run app\app.py`; tests: `tests/test_app_backend.py` (12/12) and `tests/test_app_ui.py` (6/6) |

Notebook builders, the runner (`run_nb.py`) and the findings texts are in `notebooks/_build/`.
Rebuild and run a notebook: `python notebooks\_build\build_X_nb.py`, then `python notebooks\_build\run_nb.py notebooks\0X_....ipynb`. After a rerun, re-insert the findings: `python notebooks\_build\set_findings.py <notebook> notebooks\_build\f0X.md`.

### Headline results (test year Jul 2019 – Jun 2020, 74 known stations)

| | Persistence | DT | RF | AdaBoost | HistGB | XGBoost |
|---|---|---|---|---|---|---|
| RMSE | 58.5 | 54.0 | **50.1** | 54.3 | 51.9 | 51.2 |
| Validation RMSE (used for selection) | 63.8 | 54.4 | 51.5 | 55.8 | 51.1 | **51.0** (chosen) |

## Also done (afternoon of 2026-11-30)

- **Analysis A, ablation:** 60 refits, in `reports/tables/ablation.csv` and `feature_selection.csv`; notebook `06_ablation.ipynb` with findings.
- **Feature-group fix:** `feature_group()` had put `city_nb_PM25_rollmean24` in "other pollutant history". The fix moves the city check first; the two affected ablation variants were rerun.
- **Notebook 07** re-rendered with the corrected groups and the axis fix.
- **R² context:** `src/models/r2_context.py` writes `reports/tables/r2_context.csv`. It shows why hourly R² (0.63–0.65) is lower than daily-mean R² (0.77), random splits (0.74) and 1 h horizons (0.87).
- **Documents** (Claude Docs; export to Word or PDF from the doc):
  - Report: https://claude.ai/artifact/2TuCty1F3WXY3baEdAtKBX
  - Viva guide: https://claude.ai/artifact/NfgDHYrevrqRyMoU1az9Z7

- **PDF report** (10 pages, team names at top, GitHub link at end): `reports/Project_Report.pdf`. Source: `reports/Project_Report_source.html`. To rebuild, print it to PDF with headless Edge: `msedge --headless=new --no-pdf-header-footer --print-to-pdf=<out> <html>`.
- Requirements check against ProblemStatement.pdf (2026-11-30): every item is met. The leakage tests (13/13), weather tests (8/8) and app tests (12/12 and 6/6) all pass on a rerun.

## Next steps (Claude)

1. Optional: slides for the presentation, if the course needs them.
2. Optional: commit the work to git (only when the user asks).

## Open questions for the user

- [x] **Deliverables:** a report and a viva guide were requested and written.
- [ ] Slides: not requested yet.

## Environment notes

- Python 3.13 venv in `.venv`. Install with `pip install -r requirements.txt` (now includes `shap` and `streamlit`).
- The PC has 7.7 GB of RAM, with about 1.6 GB free. Load the large tables by split (`val.parquet` and `test.parquet`), never `features_*.parquet` whole. Filter and sample with pyarrow before converting to pandas.
- **Run Python from PowerShell, not Bash.** In the Bash tool, Windows Application Control blocks pandas DLLs.
- **Smart App Control is on** (enforcing). It blocks newly installed or unrecognised DLLs ("An Application Control policy has blocked this file"), especially right after boot or right after a `pip install`. Re-running the import a few times clears it. Don't turn Smart App Control off: re-enabling it requires reinstalling Windows.
- The Kaggle token is in `C:\Users\ghole\.kaggle\access_token`. Never print it.
