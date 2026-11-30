"""Builds notebooks/04_modelling.ipynb (leakage audit + benchmark results)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# 04 · Modelling: leakage audit and model benchmark

**Task.** Forecast PM2.5 at a station **24 hours ahead** (regression), and flag hours that will be **"Poor or worse" (PM2.5 > 90 µg/m³)** (classification).

**Protocol** (DECISIONS.md D12–D19):
- Train on a 2.5 lakh stratified sample of 2015–2018.
- Tune on validation (Jan–Jun 2019) with a random search of 15 configurations per model.
- Refit the best configuration on the full training sample.
- Use the test year (Jul 2019 – Jun 2020) **once**.
- Report test results separately for the 74 **known** stations (main task) and the 33 **new** stations that have no training history.

Models are the persistence and seasonal baselines, then Decision Tree, Random Forest, AdaBoost, HistGradientBoosting and XGBoost. Each is run on all 110 features and again on PCA components.

Everything here is produced by `src/models/benchmark.py`; this notebook only reads its outputs.""")

code("""import pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import precision_recall_curve
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
TAB, FIG = ROOT/'reports'/'tables', ROOT/'reports'/'figures'/'modelling'
FIG.mkdir(parents=True, exist_ok=True)
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)

SERIES = ['#257de0','#f47230','#00b894','#f2a600','#ee7fac','#008a17','#6a4ce2','#ec4647']
INK, INK2, GRID, BASE = '#191919', '#666666', '#e7e7e7', '#9a9a9a'
MODELS = ['DecisionTree','RandomForest','AdaBoost','HistGradientBoosting','XGBoost']
COLOR = dict(zip(MODELS, SERIES))   # colour follows the model everywhere
plt.rcParams.update({'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': GRID, 'axes.axisbelow': True, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.titlecolor': INK, 'axes.titlesize': 12, 'font.size': 10,
                     'legend.frameon': False, 'figure.dpi': 110})

reg = pd.read_csv(TAB/'benchmark_regression.csv')
cls = pd.read_csv(TAB/'benchmark_classification.csv')
tune = pd.read_csv(TAB/'tuning_results.csv')
pca_var = pd.read_csv(TAB/'pca_variance.csv')
best = pd.read_csv(TAB/'best_params.csv', index_col=0)
print(reg.shape, cls.shape, tune.shape)""")

md("""## 1. Leakage audit

A feature leaks if its value at forecast time *t* uses anything that would not be available at *t*. Each row below names the risk and the control applied. The last column points to the automated check in `tests/test_leakage.py` (13 checks) or `tests/test_weather.py` (8 checks); all of them pass.

| # | Feature group / step | Leakage risk | Control | Verified by |
|---|---|---|---|---|
| 1 | **Target** `y_pm25_t24` | Imputed or smoothed target values would leak model-made numbers into the label | The target is the raw cleaned PM2.5 at t+24 h; it is **never imputed**, and rows with a missing target are dropped | test: target = raw PM2.5 at t+24 h |
| 2 | **AQI, AQI_Bucket** | AQI is computed from the same hour's PM2.5 and other pollutants over a 24 h window | **Excluded** from the features | test: AQI / AQI_Bucket not in features |
| 3 | **Current pollutants** (11) and gap fill | Interpolation uses the value *after* a gap | **Causal** diurnal-adjusted forward fill: carries the last observed anomaly forward for at most 6 h (D9, D11, D11a). The fill length can't depend on how long the gap will last | test: fills recomputed from past rows only; test: fill limit respected |
| 4 | **Lags, changes, rolling stats** | An off-by-one shift or a centred window would include *t*+1 or later | `shift(k ≥ 1)` within each station; trailing windows end at *t* inclusive; NaN across station boundaries | tests: PM25_lag24 = raw value at t−24 h; PM25_rollmean24 uses t−23 h..t only |
| 5 | **Station / city / all-India profile** | Medians computed over all years would include the test period | Medians by station (or city, or all-India) × month × hour, from **training years only** (D19 adds the all-India fallback) | test: profile = training-period median |
| 6 | **City neighbour PM2.5** | None if contemporaneous; using t+24 values would leak | Other stations in the city **at t**, plus a trailing 24 h mean | by construction (same-hour values only, `build_features.py`) |
| 7 | **Weather (strict)** `w_*` | CPCB hours sit at :30 UTC; averaging the hours either side would use an ERA5 hour 30 min *after* t | Use only the ERA5 hour at or before t (`floor(t_utc)`); 24 h aggregates end at that hour | test_weather: alignment and trailing windows |
| 8 | **Weather at t+24** `fc_*` | Real future weather, unavailable at t | **Ablation only** (Analysis A, "perfect forecast" upper bound); never in the main models | `feature_lists()` excludes `fc_` |
| 9 | **Fire counts** (FIRMS) | Same-day fires are published with a delay | Window (t−27 h, t−3 h]: allows for about 3 h of latency | test: no detections inside the last 3 h |
| 10 | **Calendar at t+24** | None: dates, weekends, holidays and Diwali are known in advance | Uses the target time on purpose | — |
| 11 | **COVID stringency at t+24** | Lockdown rules are announced in advance, so knowing tomorrow's level is a mild assumption | Kept; documented | — |
| 12 | **Train/val/test split** | A row near a boundary whose target falls in the next split | Chronological split with a **24 h buffer**: rows whose target crosses a boundary are dropped | tests: target times inside each split |
| 13 | **Sampling** | Sampling across all years | Stratified sample drawn **from training rows only**; val and test complete | `make_sample.py` |
| 14 | **Imputer, scaler, PCA** | Fitting on all rows | Medians, scaler and PCA are fitted on the **training sample only**, then applied to val and test | `benchmark.py` |
| 15 | **Model selection** | Tuning on test | The random search is scored on **validation**; the test set is scored once, after selection | `benchmark.py` |
| 16 | **Any hidden leak** | A feature that secretly encodes the target | Screen: no feature may correlate above 0.95 with the target | test: no feature has \|corr\| > 0.95 with target |
| 17 | **New stations** | Station identity and profile unknown | Reported separately (D15); the profile falls back to city or all-India | `known_station` flag |""")

md("## 2. Regression: test year, known stations (main result)")
code("""def short(m): return m.replace('Baseline: ','')
main = reg[reg.variant.isin(['-','all features'])].copy()
piv = main.pivot_table(index='model', columns='eval_set', values='RMSE').loc[:, ['val','test_known','test_new']]
tk = main[main.eval_set=='test_known'].set_index('model')
persist = tk.loc['Baseline: persistence','RMSE']
tk['RMSE skill vs persistence'] = 1 - tk.RMSE / persist
cols = ['MAE','RMSE','R2','bias','MAE_top5%','MAE_top1%','RMSE skill vs persistence','train_s','infer_ms_per_1k','size_MB']
tk[cols].sort_values('RMSE').round(3)""")

code("""order = ['Baseline: persistence','Baseline: seasonal'] + MODELS
d = tk.loc[order]
fig, ax = plt.subplots(figsize=(8, 3.8))
colors = [BASE, BASE] + [COLOR[m] for m in MODELS]
bars = ax.barh([short(m) for m in order][::-1], d.RMSE[::-1], color=colors[::-1], height=0.6)
for b, v in zip(bars, d.RMSE[::-1]):
    ax.text(v + 0.4, b.get_y() + b.get_height()/2, f'{v:.1f}', va='center', color=INK, fontsize=9)
ax.axvline(persist, color=INK2, lw=1, ls='--')
ax.set_xlabel('RMSE, µg/m³ (lower is better)'); ax.grid(axis='y', visible=False)
ax.set_title('24 h-ahead PM2.5, test year, known stations')
ax.set_xlim(0, d.RMSE.max() * 1.12)
plt.tight_layout(); plt.savefig(FIG/'rmse_test_known.png', dpi=150); plt.show()""")

md("### Known vs new stations, and validation vs test")
code("""piv.round(2)""")
code("""sets = ['val','test_known','test_new']; labels = ['Validation (H1 2019)','Test, known stations','Test, new stations']
fig, ax = plt.subplots(figsize=(9, 3.8))
names = ['Baseline: persistence'] + MODELS
w = 0.8 / len(names); x = np.arange(len(sets))
for i, m in enumerate(names):
    ax.bar(x + (i - len(names)/2 + 0.5) * w, piv.loc[m, sets], w * 0.9,
           color=BASE if m.startswith('Baseline') else COLOR[m], label=short(m))
ax.set_xticks(x, labels); ax.set_ylabel('RMSE, µg/m³'); ax.grid(axis='x', visible=False)
ax.legend(ncol=3, fontsize=8, loc='upper right'); ax.set_title('RMSE by evaluation set')
plt.tight_layout(); plt.savefig(FIG/'rmse_by_eval_set.png', dpi=150); plt.show()""")

md("""### Extreme events

The overall RMSE is dominated by ordinary hours. For public health the high-pollution hours matter most, so the table below shows MAE on the top 5% and top 1% of actual test-year values (known stations).""")
code("""tk.loc[order, ['MAE','MAE_top5%','MAE_top1%','bias']].round(1)""")

md("## 3. PCA vs all features")
code("""print(f"PCA keeps {int((pca_var.cumulative < 0.95).sum() + 1)} of {len(pca_var)} components for 95% variance")
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(np.arange(1, len(pca_var)+1), pca_var.cumulative, color=SERIES[0], lw=2)
ax.axhline(0.95, color=INK2, lw=1, ls='--'); ax.set_ylim(0, 1.02)
ax.set_xlabel('number of components'); ax.set_ylabel('cumulative explained variance')
ax.set_title('PCA on the standardised training features')
plt.tight_layout(); plt.savefig(FIG/'pca_variance.png', dpi=150); plt.show()""")
code("""pv = reg[reg.model.isin(MODELS) & (reg.eval_set=='test_known')].pivot_table(index='model', columns='variant', values='RMSE').loc[MODELS]
pv.columns = ['all features' if c == 'all features' else 'PCA' for c in pv.columns]
pv['PCA - all (RMSE)'] = pv['PCA'] - pv['all features']
display(pv.round(2))
fig, ax = plt.subplots(figsize=(8, 3.4)); x = np.arange(len(MODELS))
ax.bar(x - 0.2, pv['all features'], 0.38, color=[COLOR[m] for m in MODELS], label='all features')
ax.bar(x + 0.2, pv['PCA'], 0.38, color=[COLOR[m] for m in MODELS], alpha=0.45, hatch='//', edgecolor='white', label='PCA (95% variance)')
ax.set_xticks(x, MODELS, fontsize=9); ax.set_ylabel('RMSE, µg/m³'); ax.grid(axis='x', visible=False)
ax.axhline(persist, color=INK2, lw=1, ls='--'); ax.text(4.45, persist, 'persistence', color=INK2, fontsize=8, va='bottom', ha='right')
ax.legend(fontsize=8, loc='lower right'); ax.set_title('Test RMSE, known stations: all features vs PCA')
plt.tight_layout(); plt.savefig(FIG/'pca_vs_all.png', dpi=150); plt.show()""")

md("""## 4. Classification: "Poor or worse" tomorrow

Two ways to get the alert:
- **Derived:** threshold the regression forecast at 90.
- **Direct:** train a classifier on the binary label and threshold it at p > 0.5.

PR-AUC is the threshold-free comparison; precision, recall and F1 are reported at the stated thresholds. In the test year, 23% of known-station hours are Poor or worse, against 30% in validation.""")
code("""ck = cls[(cls.eval_set=='test_known') & ~cls.variant.str.startswith('PCA')].copy()
ck['model'] = ck.model.map(short)
display(ck.pivot_table(index='model', columns='variant', values=['F1','PR_AUC','precision','recall']).round(3))""")
code("""tp = pd.read_parquet(ROOT/'reports'/'predictions'/'test_predictions.parquet')
k = tp[tp.known_station == 1]
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for m in MODELS:
    pr, rc, _ = precision_recall_curve(k.y_poor_t24, k[f'proba_{m}'])
    ax.plot(rc, pr, color=COLOR[m], lw=2, label=m)
p_, r_, _ = precision_recall_curve(k.y_poor_t24, k.pred_persistence)
ax.plot(r_, p_, color=BASE, lw=2, ls='--', label='persistence')
ax.axhline(k.y_poor_t24.mean(), color=GRID, lw=1)
ax.set_xlabel('recall'); ax.set_ylabel('precision'); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
ax.legend(fontsize=8, loc='lower left'); ax.set_title('Precision-recall, direct classifiers, test known stations')
plt.tight_layout(); plt.savefig(FIG/'pr_curves.png', dpi=150); plt.show()""")

md("## 5. Tuning and cost")
code("""fig, ax = plt.subplots(figsize=(8, 3.2))
for i, m in enumerate(MODELS):
    v = tune[tune.model == m].val_RMSE
    ax.scatter(np.full(len(v), i) + np.random.default_rng(0).uniform(-0.12, 0.12, len(v)), v, s=28,
               color=COLOR[m], edgecolor='white', linewidth=1.5, zorder=3)
    ax.scatter([i], [v.min()], s=90, facecolor='none', edgecolor=INK, lw=1.5, zorder=4)
ax.set_xticks(range(len(MODELS)), MODELS, fontsize=9); ax.grid(axis='x', visible=False)
ax.set_ylabel('validation RMSE'); ax.set_title('Random search: 15 configurations per model (circled = chosen)')
plt.tight_layout(); plt.savefig(FIG/'tuning_spread.png', dpi=150); plt.show()
best""")
code("""cost = tk.loc[MODELS, ['RMSE','train_s','infer_ms_per_1k','size_MB']].rename(columns={
    'train_s': 'refit time (s, 2.5 lakh rows)', 'infer_ms_per_1k': 'predict (ms / 1k rows)', 'size_MB': 'model size (MB)'})
cost.round(2)""")

md("""## 6. Spatial robustness: leave-one-city-out (D13)

The main task forecasts for **known** stations. To see how much the model depends on having trained on a city, `src/models/loco.py` retrains the chosen model (XGBoost, same hyperparameters) **17 times, each time without one city**. Each run is scored on that city's test-year rows.

The held-out city is treated as truly new: its "typical level" feature is replaced by the all-India month × hour profile, which is what fix D19 gives a city with no history. Its own recent readings stay, because a newly monitored city has those at forecast time.""")
code("""loco = pd.read_csv(TAB/'loco.csv')
r = loco.pivot_table(index='city', columns='variant', values='RMSE'); b = loco.pivot_table(index='city', columns='variant', values='bias')
L = pd.DataFrame({'n test rows': loco.groupby('city').n.first(), 'RMSE city held out': r['city held out (new city)'],
                  'RMSE city in training': r['city in training (main model)'], 'RMSE persistence': r['persistence'],
                  'bias held out': b['city held out (new city)']})
L['penalty'] = L['RMSE city held out'] - L['RMSE city in training']
L['beats persistence'] = L['RMSE city held out'] < L['RMSE persistence']
L = L.sort_values('bias held out')
pooled = loco.groupby('variant').apply(lambda g: np.sqrt((g.RMSE**2 * g.n).sum() / g.n.sum()), include_groups=False)
print('row-weighted RMSE over all 17 cities:', pooled.round(2).to_dict())
print(f"held-out model beats persistence in {L['beats persistence'].sum()} of {len(L)} cities")
display(L.round(1))
fig, ax = plt.subplots(figsize=(8, 0.34*len(L) + 1)); y = np.arange(len(L))
ax.scatter(L['RMSE persistence'], y, color=BASE, s=40, label='persistence', zorder=3)
ax.scatter(L['RMSE city in training'], y, color=COLOR['XGBoost'], s=40, label='XGBoost, city in training', zorder=3)
ax.scatter(L['RMSE city held out'], y, facecolor='white', edgecolor=COLOR['XGBoost'], lw=2, s=46, label='XGBoost, city held out', zorder=4)
ax.set_yticks(y, L.index, fontsize=8); ax.grid(axis='y', visible=False); ax.set_xlabel('test RMSE, µg/m³')
ax.legend(fontsize=8, loc='upper right'); ax.set_title('Leave-one-city-out: clean cities (top) are over-forecast when held out')
plt.tight_layout(); plt.savefig(FIG/'leave_one_city_out.png', dpi=150); plt.show()""")
md("## 7. Conclusions\n\n_(Written after the run; see the next cell.)_")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, r"d:\ML Project\notebooks\04_modelling.ipynb")
print("written", len(C), "cells")
