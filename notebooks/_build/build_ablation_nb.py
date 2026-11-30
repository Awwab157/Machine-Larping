"""Builds notebooks/06_ablation.ipynb (Analysis A)."""
import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# 06 · Analysis A: feature ablation, perfect-forecast weather, feature selection vs PCA

**Questions.**
1. Which feature groups actually help each model?
2. How much would a **perfect weather forecast** help? This is an upper bound, since real forecasts have errors.
3. Does a **selected feature subset** match all features? How does it compare with **PCA**?

**Method** (`src/models/ablation.py`). Every model keeps the hyperparameters tuned in the benchmark and is refitted on the same 2.5 lakh training rows. The variants are:
- each of the 9 feature groups removed in turn;
- `fc_` weather at the target time added;
- a selected subset: a correlation filter (|r| > 0.95), then the smallest set covering 95% of permutation importance on validation.

Scores are on validation and on the test year at known stations. ΔRMSE > 0 means the model got **worse** without the group, so the group was useful.""")

code("""import pandas as pd, numpy as np, matplotlib.pyplot as plt, sys
from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT/'src'/'models'))
from common import feature_group, feature_lists, load
TAB = ROOT/'reports'/'tables'; FIG = ROOT/'reports'/'figures'/'ablation'; FIG.mkdir(parents=True, exist_ok=True)
SERIES = ['#257de0','#f47230','#00b894','#f2a600','#ee7fac','#008a17','#6a4ce2','#ec4647']
INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'
MODELS = ['DecisionTree','RandomForest','AdaBoost','HistGradientBoosting','XGBoost']
COLOR = dict(zip(MODELS, SERIES))
DIVERGE = LinearSegmentedColormap.from_list('div', ['#1f68c2', '#a6c9f2', '#efefef', '#f4a7a0', '#c4302b'])
plt.rcParams.update({'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': GRID, 'axes.axisbelow': True, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.titlecolor': INK, 'axes.titlesize': 12, 'font.size': 10,
                     'legend.frameon': False, 'figure.dpi': 110})
ab = pd.read_csv(TAB/'ablation.csv')
sel = pd.read_csv(TAB/'feature_selection.csv')
reg = pd.read_csv(TAB/'benchmark_regression.csv')
models = [m for m in MODELS if m in set(ab.model)]
print(ab.groupby('model').size().to_dict())""")

md("## 1. Feature groups")
code("""import pyarrow.parquet as pq
feats, fc = feature_lists(pq.read_schema(ROOT/'data'/'processed'/'train_sample.parquet').names)
g = pd.Series([feature_group(f) for f in feats], index=feats)
pd.DataFrame({'n features': g.value_counts(), 'examples': g.groupby(g).apply(lambda s: ', '.join(s.index[:5]) + (' …' if len(s) > 5 else ''))})""")

md("## 2. Ablation: ΔRMSE when a group is removed")
code("""def delta(es):
    a = ab[ab.eval_set == es].pivot_table(index='variant', columns='model', values='RMSE')[models]
    return a.drop('all features') - a.loc['all features'], a.loc['all features']
dt, ref_t = delta('test_known'); dv, ref_v = delta('val')
rows = [r for r in dt.index if r.startswith('without')]
print('RMSE with all features (test, known stations):', ref_t.round(2).to_dict())
display(dt.loc[rows].round(2).style.background_gradient(cmap=DIVERGE, vmin=-3, vmax=3).format('{:+.2f}'))
display(dv.loc[rows].round(2).rename_axis('validation ΔRMSE'))""")

code("""d = dt.loc[rows].copy(); d.index = [r.replace('without ', '') for r in d.index]
d = d.loc[d.mean(1).sort_values(ascending=False).index]
lim = max(1, np.nanmax(np.abs(d.values)))
fig, ax = plt.subplots(figsize=(8, 4.6))
im = ax.imshow(d.values, cmap=DIVERGE, norm=TwoSlopeNorm(0, -lim, lim), aspect='auto')
ax.set_xticks(range(len(models)), models, rotation=20, ha='right'); ax.set_yticks(range(len(d)), d.index); ax.grid(False)
for i in range(d.shape[0]):
    for j in range(d.shape[1]):
        val = d.values[i, j]
        ax.text(j, i, f'{val:+.1f}', ha='center', va='center', fontsize=8, color='white' if abs(val) > lim*0.6 else INK)
plt.colorbar(im, ax=ax, label='ΔRMSE when removed (red = group helped)')
ax.set_title('Ablation on the test year, known stations')
plt.tight_layout(); plt.savefig(FIG/'ablation_heatmap.png', dpi=150); plt.show()""")

md("""## 3. Value of a perfect weather forecast

The main models use weather **at t** only. The `fc_` variant adds the actual ERA5 weather **at t+24 h**, which is what a perfect forecast would supply. The gap between the two is an upper bound on what an operational system gains by feeding in a numerical weather forecast.""")
code("""pf = [r for r in dt.index if r.startswith('all + perfect')][0]
tab = pd.DataFrame({'RMSE all features': ref_t, 'RMSE + perfect forecast': ref_t + dt.loc[pf]})
tab['gain, µg/m³'] = -dt.loc[pf]; tab['gain, %'] = 100 * tab['gain, µg/m³'] / tab['RMSE all features']
tab.round(2)""")

md("## 4. Feature selection vs all features vs PCA")
code("""corr_drop = sel[sel.step == 'correlation']
pi = sel[sel.step == 'permutation'].sort_values('importance', ascending=False)
print(f"correlation filter dropped {len(corr_drop)} features; permutation importance kept {int(pi.selected.sum())} of {len(pi)}")
display(corr_drop[['feature', 'detail']])
fig, ax = plt.subplots(figsize=(8, 6)); top = pi.head(30)
ax.barh(top.feature[::-1], top.importance[::-1], color=np.where(top.selected[::-1], SERIES[0], '#c4c4c4'), height=0.6)
ax.set_xlabel('validation RMSE increase when shuffled, µg/m³'); ax.grid(axis='y', visible=False)
ax.set_title('Permutation importance (HistGB selector), top 30; blue = selected')
plt.tight_layout(); plt.savefig(FIG/'selection_importance.png', dpi=150); plt.show()""")
code("""sv = [r for r in dt.index if r.startswith('selected')][0]
pca = reg[(reg.eval_set == 'test_known') & reg.variant.str.startswith('PCA')].set_index('model').RMSE
n_pca = reg[reg.variant.str.startswith('PCA')].variant.iloc[0]
cmp = pd.DataFrame({'all 110 features': ref_t, sv: ref_t + dt.loc[sv], n_pca: pca.reindex(models)})
display(cmp.round(2))
dsel, dpca = cmp[sv] - cmp['all 110 features'], cmp[n_pca] - cmp['all 110 features']
fig, ax = plt.subplots(figsize=(8.5, 3.6)); x = np.arange(len(models)); w = 0.36
b1 = ax.bar(x - w/2, dsel, w*0.92, color=SERIES[0], label=sv)
b2 = ax.bar(x + w/2, dpca, w*0.92, color='#9a9a9a', label=n_pca)
for bars in (b1, b2):
    for b in bars:
        v = b.get_height(); ax.text(b.get_x() + b.get_width()/2, v + (0.08 if v >= 0 else -0.08), f'{v:+.1f}',
                                    ha='center', va='bottom' if v >= 0 else 'top', fontsize=8, color=INK)
ax.axhline(0, color=INK2, lw=1); ax.set_xticks(x, models, fontsize=9); ax.grid(axis='x', visible=False)
ax.set_ylabel('change in test RMSE vs all 110 features'); ax.legend(fontsize=8, loc='upper left')
ax.set_title('32 selected features match all 110 for the ensembles;\\nPCA costs up to 3 µg/m³ (above zero = worse)', fontsize=10)
plt.tight_layout(); plt.savefig(FIG/'all_selected_pca.png', dpi=150); plt.show()""")

md("## 5. Findings\n\n_(Written after the run.)_")

nb = nbf.v4.new_notebook(); nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, r"d:\ML Project\notebooks\06_ablation.ipynb")
print("written", len(C), "cells")
