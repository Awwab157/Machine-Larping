"""Builds notebooks/07_explainability.ipynb (Analysis F)."""
import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# 07 · Analysis F: explainability

**Questions.**
1. What drives the 24 h-ahead PM2.5 forecast?
2. Do the models agree on it?
3. Do the learned relationships make **physical sense**?

**Methods**
- **SHAP (TreeSHAP)** on 1,000 test-year rows from known stations, for Decision Tree, Random Forest, HistGradientBoosting and XGBoost. XGBoost uses its exact built-in TreeSHAP (`pred_contribs`). Random Forest uses 400 rows because its deep trees make TreeSHAP slow.
- **AdaBoost** has no TreeSHAP support, so all five models are also compared with **permutation importance** on validation, which works for any model.
- **Partial dependence** on boundary-layer height, wind speed and relative humidity.
- A **physical-sense check**: the sign of each driver's effect against what atmospheric science expects.""")

code("""import sys, time, joblib, numpy as np, pandas as pd, matplotlib.pyplot as plt, shap, xgboost as xgb
from pathlib import Path
from sklearn.inspection import permutation_importance, partial_dependence
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT/'src'/'models'))
from common import load, feature_lists, feature_group
FIG = ROOT/'reports'/'figures'/'explainability'; FIG.mkdir(parents=True, exist_ok=True)
TAB, MOD = ROOT/'reports'/'tables', ROOT/'models'
SERIES = ['#257de0','#f47230','#00b894','#f2a600','#ee7fac','#008a17','#6a4ce2','#ec4647']
INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'
BLUES = ['#d6e6f9','#a6c9f2','#6fa6ea','#3f86e0','#1f68c2','#14498a']
MODELS = ['DecisionTree','RandomForest','AdaBoost','HistGradientBoosting','XGBoost']
COLOR = dict(zip(MODELS, SERIES))
plt.rcParams.update({'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': GRID, 'axes.axisbelow': True, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.titlecolor': INK, 'axes.titlesize': 12, 'font.size': 10,
                     'legend.frameon': False, 'figure.dpi': 110})

reg = pd.read_csv(TAB/'benchmark_regression.csv')
v = reg[(reg.eval_set=='val') & (reg.variant=='all features')].set_index('model').RMSE.loc[MODELS]
BEST = v.drop('AdaBoost').idxmin()   # best TreeSHAP-capable model, chosen on validation
print(v.round(2).to_dict(), '-> explained in depth:', BEST)

pre = joblib.load(MOD/'preprocess_pca.joblib'); imputer, feats = pre['imputer'], pre['features']
models = {m: joblib.load(MOD/f'{m}_reg.joblib') for m in MODELS}
NATIVE = {'HistGradientBoosting', 'XGBoost'}
import pyarrow as pa, pyarrow.dataset as pds
def read_rows(split, flt=None, n=None, seed=0):
    '''Filter and sample inside pyarrow so the full table never becomes a DataFrame (7.7 GB RAM PC).'''
    d = pds.dataset(ROOT/'data'/'processed'/f'{split}.parquet')
    t = d.to_table(filter=flt)
    if n is not None:
        t = t.take(np.sort(np.random.default_rng(seed).choice(t.num_rows, n, replace=False)))
    return t.to_pandas()
rng = np.random.default_rng(0)
S = read_rows('test', pds.field('known_station') == 1, n=1000, seed=0)
X_raw = S[feats].to_numpy(np.float32); X_imp = imputer.transform(S[feats])
X = lambda m: X_raw if m in NATIVE else X_imp
print(len(feats), 'features;', len(S), 'explained rows')""")

md("## 1. SHAP values for the four tree models")
code("""SH, base = {}, {}
for m in ['DecisionTree','HistGradientBoosting','XGBoost','RandomForest']:
    t0 = time.perf_counter()
    n = 400 if m == 'RandomForest' else len(S)
    if m == 'XGBoost':
        c = models[m].get_booster().predict(xgb.DMatrix(X_raw[:n], missing=np.nan), pred_contribs=True)
        SH[m], base[m] = c[:, :-1], c[0, -1]
    else:
        ex = shap.TreeExplainer(models[m])
        SH[m], base[m] = ex.shap_values(X(m)[:n], check_additivity=False), np.ravel(ex.expected_value)[0]
    # additivity: base + sum(SHAP) must equal the model's prediction
    gap = np.abs(base[m] + SH[m].sum(1) - models[m].predict(X(m)[:n])).max()
    print(f'{m:<22} {n} rows  {time.perf_counter()-t0:5.1f}s   max |base+sum(SHAP) - prediction| = {gap:.3f}')""")

code("""mabs = pd.DataFrame({m: np.abs(SH[m]).mean(0) for m in SH}, index=feats)
top = mabs[BEST].sort_values(ascending=False).head(20)
fig, ax = plt.subplots(figsize=(7.5, 6))
ax.barh(top.index[::-1], top.values[::-1], color=COLOR[BEST], height=0.6)
ax.set_xlabel('mean |SHAP|, µg/m³'); ax.grid(axis='y', visible=False)
ax.set_title(f'{BEST}: top 20 drivers of the 24 h-ahead forecast')
plt.tight_layout(); plt.savefig(FIG/'shap_top20.png', dpi=150); plt.show()""")

code("""# beeswarm: each dot is one forecast; colour = the feature's value (light = low, dark = high)
top12 = top.index[:12]; sv = SH[BEST]; fi = {f: i for i, f in enumerate(feats)}
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list('blues', BLUES)
fig, ax = plt.subplots(figsize=(8, 5.5))
for row, f in enumerate(top12[::-1]):
    s = sv[:, fi[f]]; val = S[f].to_numpy(float)
    pct = pd.Series(val).rank(pct=True).to_numpy()
    y = row + rng.uniform(-0.3, 0.3, len(s))
    ax.scatter(s, y, c=np.where(np.isnan(pct), 0.5, pct), cmap=cmap, s=7, vmin=0, vmax=1, linewidths=0)
ax.axvline(0, color=INK2, lw=1); ax.set_yticks(range(len(top12)), top12[::-1]); ax.grid(axis='y', visible=False)
ax.set_xlabel('SHAP value: push on the forecast, µg/m³'); ax.set_title(f'{BEST}: direction of each driver')
sm = plt.cm.ScalarMappable(cmap=cmap); plt.colorbar(sm, ax=ax, label='feature value (percentile)', ticks=[0, 1]).ax.set_yticklabels(['low', 'high'])
plt.tight_layout(); plt.savefig(FIG/'shap_beeswarm.png', dpi=150); plt.show()""")

md("## 2. Which feature groups matter, and do the models agree?")
code("""grp = mabs.groupby(lambda f: feature_group(f)).sum()
share = grp / grp.sum()
order = share.mean(axis=1).sort_values(ascending=False).index
share = share.loc[order, [m for m in MODELS if m in share]]
display((100*share).round(1).rename(columns=lambda c: f'{c} %'))
fig, ax = plt.subplots(figsize=(9, 3.8)); x = np.arange(len(order)); w = 0.8/share.shape[1]
for i, m in enumerate(share.columns):
    ax.bar(x + (i - share.shape[1]/2 + 0.5)*w, share[m]*100, w*0.9, color=COLOR[m], label=m)
ax.set_xticks(x, order, rotation=25, ha='right', fontsize=9); ax.set_ylabel('% of total mean |SHAP|')
ax.grid(axis='x', visible=False); ax.legend(fontsize=8); ax.set_title('Share of explanation by feature group (SHAP)')
plt.tight_layout(); plt.savefig(FIG/'shap_groups.png', dpi=150); plt.show()""")

code("""ranks = pd.DataFrame({m: mabs[m].sort_values(ascending=False).index[:10] for m in mabs.columns}, index=range(1, 11))
ranks""")

md("""### Permutation importance for all five models, including AdaBoost

Each feature is shuffled in turn on 10,000 validation rows, and the rise in RMSE is the importance. Unlike SHAP this works for any model, AdaBoost included.""")
code("""vs = read_rows('val', n=10_000, seed=1)
yv = vs.y_pm25_t24.to_numpy()
PI = {}
for m in MODELS:
    t0 = time.perf_counter()
    Xv = vs[feats].to_numpy(np.float32) if m in NATIVE else imputer.transform(vs[feats])
    r = permutation_importance(models[m], Xv, yv, n_repeats=2, scoring='neg_root_mean_squared_error', random_state=0, n_jobs=1)
    PI[m] = pd.Series(r.importances_mean, index=feats)
    print(f'{m:<22} {time.perf_counter()-t0:5.0f}s')
PI = pd.DataFrame(PI); PI.to_csv(TAB/'permutation_importance.csv')
pg = PI.clip(lower=0).groupby(lambda f: feature_group(f)).sum()
display((100 * pg / pg.sum()).loc[order].round(1).rename(columns=lambda c: f'{c} %'))
pd.DataFrame({m: PI[m].sort_values(ascending=False).index[:10] for m in MODELS}, index=range(1, 11))""")

md("""## 3. Physical-sense check

For each driver, the table sets the direction atmospheric science expects against the direction the model learned. The learned direction is the Spearman correlation between a feature's value and its SHAP value; a negative correlation means higher values push the forecast down.

| Driver | Expected effect on PM2.5 | Why |
|---|---|---|
| `w_blh`, `w_blh_mean24` (boundary-layer height) | − | A deeper mixing layer dilutes pollution; shallow night-time and winter layers trap it |
| `w_wspd`, `w_wspd_mean24` (wind speed) | − | Ventilation carries pollution away |
| `w_rain_sum24` (rain) | − | Wet deposition washes particles out |
| `w_temp` (temperature) | − | Cold months bring inversions, heating and biomass burning |
| `fire_upwind300_24h`, `fire_n300_72h` | + | Smoke from crop-residue fires, especially upwind |
| `PM25`, `PM25_rollmean24` | + | Pollution persists |
| `station_profile_PM25` | + | The station's typical level at that month and hour |
| `covid_stringency` | − | Lockdown cut traffic and industry |
| `w_rh` (relative humidity) | ambiguous | Humid winter fog raises PM (hygroscopic growth, inversions), but humid monsoon air lowers it |""")
code("""from scipy.stats import spearmanr
expect = {'w_blh': -1, 'w_blh_mean24': -1, 'w_wspd': -1, 'w_wspd_mean24': -1, 'w_rain_sum24': -1, 'w_temp': -1,
          'fire_upwind300_24h': 1, 'fire_n300_72h': 1, 'PM25': 1, 'PM25_rollmean24': 1, 'station_profile_PM25': 1,
          'covid_stringency': -1, 'w_rh': 0}
rows = []
for f, e in expect.items():
    r = {'feature': f, 'expected': {1: '+', -1: '−', 0: '±'}[e], 'rank in ' + BEST: int((mabs[BEST] > mabs.at[f, BEST]).sum()) + 1}
    for m in SH:
        n = len(SH[m]); val = S[f].to_numpy(float)[:n]; ok = ~np.isnan(val)
        rho = spearmanr(val[ok], SH[m][ok, fi[f]]).statistic if ok.sum() > 30 and np.nanstd(val[ok]) > 0 else np.nan
        r[f'rho {m}'] = rho
    obs = r[f'rho {BEST}']
    r['verdict'] = ('n/a (rarely used)' if np.isnan(obs) or abs(obs) < 0.1 else
                    'consistent' if e == 0 or np.sign(obs) == e else 'CONTRADICTS')
    rows.append(r)
phys = pd.DataFrame(rows).set_index('feature'); phys.to_csv(TAB/'physical_sense_check.csv')
phys.round(2)""")

code("""fig, axes = plt.subplots(2, 3, figsize=(11, 6))
for ax, f, lab in zip(axes.ravel(), ['w_blh','w_wspd_mean24','w_rain_sum24','w_temp','fire_upwind300_24h','w_rh'],
                      ['boundary-layer height (m)','wind speed, 24 h mean (km/h)','rain, past 24 h (mm)',
                       'temperature (°C)','upwind fires within 300 km, 24 h','relative humidity (%)']):
    val, s = S[f].to_numpy(float), SH[BEST][:, fi[f]]
    ax.scatter(val, s, s=6, color=COLOR[BEST], alpha=0.35, linewidths=0)
    ok = ~np.isnan(val); q = pd.qcut(pd.Series(val[ok]).rank(method='first'), 12, labels=False)
    b = pd.DataFrame({'x': val[ok], 's': s[ok], 'q': q.to_numpy()}).groupby('q').median()
    ax.plot(b.x, b.s, color=INK, lw=2)
    ax.axhline(0, color=INK2, lw=1); ax.set_xlabel(lab, fontsize=9); ax.set_ylabel('SHAP, µg/m³', fontsize=9)
    if f in ('w_rain_sum24', 'fire_upwind300_24h'): ax.set_xscale('symlog'); ax.set_xlim(left=0)
fig.suptitle(f'{BEST}: how weather and fires push the forecast (black = binned median)', color=INK)
plt.tight_layout(); plt.savefig(FIG/'shap_dependence_weather.png', dpi=150); plt.show()""")

md("""### Partial dependence

The partial-dependence curve is the forecast averaged over the explained rows while one feature is held at each grid value. Each curve is drawn as the change from its value at the lowest grid point, so the five models share one scale. Unlike a SHAP dependence plot it holds everything else fixed, so it shows the model's average response to that feature alone.""")
code("""fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, f, lab in zip(axes, ['w_blh', 'w_wspd', 'w_rh'], ['boundary-layer height (m)', 'wind speed (km/h)', 'relative humidity (%)']):
    j = fi[f]
    for m in ['DecisionTree', 'RandomForest', 'HistGradientBoosting', 'XGBoost', 'AdaBoost']:
        Xm = X(m)[:400]
        # method='brute' for every model: sklearn's fast 'recursion' method for HistGB drops the baseline, so curves would not compare
        pdp = partial_dependence(models[m], Xm, [j], grid_resolution=20, percentiles=(0.05, 0.95), kind='average', method='brute')
        ax.plot(pdp['grid_values'][0], pdp['average'][0] - pdp['average'][0][0], color=COLOR[m], lw=2, label=m)
    ax.axhline(0, color=INK2, lw=1); ax.set_xlabel(lab); ax.set_ylabel('change in average forecast, µg/m³')
axes[0].legend(fontsize=7)
fig.suptitle('Partial dependence, all five models (5th–95th percentile of each feature)', color=INK)
plt.tight_layout(); plt.savefig(FIG/'partial_dependence.png', dpi=150); plt.show()""")

md("## 4. One forecast, explained: Delhi on Diwali night 2019")
code("""typ = pds.dataset(ROOT/'data'/'processed'/'test.parquet').schema.field('Datetime').type
ts = lambda x: pa.scalar(pd.Timestamp(x).to_datetime64(), type=typ)
d = read_rows('test', (pds.field('City') == 'Delhi') & (pds.field('Datetime') >= ts('2019-10-26 20:00')) & (pds.field('Datetime') <= ts('2019-10-27 06:00')))
r = d.loc[[d.y_pm25_t24.idxmax()]]          # the worst post-Diwali hour at any Delhi station
Xr = r[feats].to_numpy(np.float32) if BEST in NATIVE else imputer.transform(r[feats])
if BEST == 'XGBoost':
    c = models[BEST].get_booster().predict(xgb.DMatrix(Xr, missing=np.nan), pred_contribs=True)[0]; contrib, b0 = c[:-1], c[-1]
else:
    ex = shap.TreeExplainer(models[BEST]); contrib, b0 = ex.shap_values(Xr, check_additivity=False)[0], np.ravel(ex.expected_value)[0]
pred = models[BEST].predict(Xr)[0]
s = pd.Series(contrib, index=feats); s = s.reindex(s.abs().sort_values(ascending=False).index)
show = s.head(12); rest = s.iloc[12:].sum()
print(f"{r.StationId.iloc[0]}  forecast made {r.Datetime.iloc[0]} for {r.Datetime.iloc[0] + pd.Timedelta(hours=24)} | actual {r.y_pm25_t24.iloc[0]:.0f}, "
      f"forecast {pred:.0f}, baseline (average forecast) {b0:.0f}")
fig, ax = plt.subplots(figsize=(8, 4.8))
labels = [f'{f} = {r[f].iloc[0]:.3g}' for f in show.index] + ['all other features']
vals = list(show.values) + [rest]
ax.barh(labels[::-1], vals[::-1], color=[SERIES[7] if v > 0 else SERIES[0] for v in vals[::-1]], height=0.6)
ax.axvline(0, color=INK2, lw=1); ax.grid(axis='y', visible=False); ax.set_xlabel('contribution, µg/m³ (red raises, blue lowers)')
ax.set_title(f'Why {BEST} forecast {pred:.0f} µg/m³ (actual {r.y_pm25_t24.iloc[0]:.0f})')
plt.tight_layout(); plt.savefig(FIG/'local_diwali_delhi.png', dpi=150); plt.show()""")

md("## 5. Findings\n\n_(Written after the run.)_")

nb = nbf.v4.new_notebook(); nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, r"d:\ML Project\notebooks\07_explainability.ipynb")
print("written", len(C), "cells")
