"""Generate notebooks/03_cleaning.ipynb."""
import sys
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 03 · Cleaning faulty readings and choosing an imputation method

Implements decisions **D7–D9** (see `DECISIONS.md`):
- **Fault rules** (`src/data/clean.py`): values that are implausible, out of PM order, flat-lined for 24 h or more, or isolated PM spikes are set to missing. Values at the instrument ceiling are kept and flagged as censored. Xylene is dropped.
- **Imputation**: only feature gaps of **6 h or less** are filled. The method is chosen below by a masking experiment. The **target is never imputed**.
""")

code(r"""
import sys, subprocess
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
INT = ROOT / 'data' / 'interim'
FIG = ROOT / 'reports' / 'figures' / 'cleaning'; FIG.mkdir(parents=True, exist_ok=True)
if not (INT / 'station_hour_clean.parquet').exists():
    subprocess.run([sys.executable, str(ROOT / 'src' / 'data' / 'clean.py')], check=True)
SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
mpl.rcParams.update({'font.family': 'Segoe UI', 'font.size': 9, 'text.color': INK, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'axes.titlesize': 11, 'axes.titleweight': 'semibold',
    'axes.titlelocation': 'left', 'lines.linewidth': 2, 'legend.frameon': False, 'figure.dpi': 110, 'savefig.dpi': 130, 'savefig.bbox': 'tight'})
c = pd.read_parquet(INT / 'station_hour_clean.parquet')
audit = pd.read_csv(INT / 'cleaning_audit.csv')
print(f'{len(c):,} rows, {c.shape[1]} columns')
""")

md("## 1 · What the fault rules removed")

code(r"""
audit
""")

md("""
**Interpretation.** Most rules remove less than 1% of a pollutant's readings. The exceptions are flat-lines in **Benzene (18%), Toluene (17%), CO (7%) and NOx (6%)**. Between 92% and 97% of those are **exact zeros held for a median of about 10 days**, and sometimes for up to 4 months, across 50–74 stations. Ambient benzene or NOx at exactly 0.0 for days in an Indian city is physically implausible, so this is a dead sensor or logger rather than clean air. Zeros in shorter runs (for example, about 100k for Benzene) are kept, since they may be genuine readings below the detection limit.

Values at the ceiling (PM2.5 ≥ 999: 649 h; PM10: 431 h) are kept and flagged, because genuine episodes such as Diwali reach the analyser's limit.
""")

md("""
## 2 · Imputation: masking experiment

We hide blocks of **L = 1, 3 and 6 hours** where the true values are known (the hour before and the hour after each block are also observed), fill them with each method, and measure the MAE against the truth.

| Method | Uses future values? | Idea |
|---|---|---|
| Forward fill | No (causal) | Repeat the last observed value |
| Linear interpolation | **Yes** | Straight line between the values before and after the gap |
| Seasonal profile | No* | The station's median for that month and hour of day |
| Diurnal-adjusted forward fill | No* | Carry forward the last value's deviation from the station × month × hour profile |

\*The profile is computed here from all years, which is fine for a method comparison. In the pipeline it would be computed from training years only.

**Why causality matters for this project.** The features are lags of the series at forecast time *t*. If a gap runs up to *t*, linear interpolation fills it using values observed **after** *t*, which leaks the future into the lag features. Forward fill and the diurnal-adjusted forward fill never look ahead.
""")

code(r"""
cols = ['PM2.5', 'PM10', 'NO2', 'CO', 'O3', 'SO2', 'NH3']
sid = c.StationId.to_numpy()
key_m, key_h = c.Datetime.dt.month.to_numpy(), c.Datetime.dt.hour.to_numpy()
rng = np.random.default_rng(42)
rows = []
for col in cols:
    x = c[col].to_numpy(dtype=float)
    prof = c.groupby(['StationId', c.Datetime.dt.month, c.Datetime.dt.hour])[col].transform('median').to_numpy()
    bad = np.isnan(x).astype(np.int64)
    cs = np.concatenate([[0], np.cumsum(bad)])  # cs[k] = number of NaN in x[:k]
    n = len(x)
    for L in [1, 3, 6]:
        i = np.arange(1, n - L)
        ok = (cs[i + L + 1] - cs[i - 1] == 0) & (sid[i - 1] == sid[i + L]) & ~np.isnan(prof[i - 1])
        starts = rng.choice(i[ok], size=min(40_000, ok.sum()), replace=False)
        k = np.arange(L)
        idx = starts[:, None] + k[None, :]
        truth = x[idx]
        before, after = x[starts - 1][:, None], x[starts + L][:, None]
        preds = {
            'Forward fill': np.repeat(before, L, axis=1),
            'Linear interpolation': before + (after - before) * (k + 1)[None, :] / (L + 1),
            'Seasonal profile': prof[idx],
            'Diurnal-adjusted ffill': (before - prof[starts - 1][:, None]) + prof[idx],
        }
        for m, p in preds.items():
            ok2 = ~np.isnan(p)
            rows.append({'pollutant': col, 'gap (h)': L, 'method': m, 'MAE': np.abs(p[ok2] - truth[ok2]).mean(), 'n': int(ok2.sum())})
res = pd.DataFrame(rows)
tbl = res.pivot_table(index=['pollutant', 'gap (h)'], columns='method', values='MAE').round(2)
tbl['best'] = tbl.idxmin(axis=1)
tbl
""")

code(r"""
methods = ['Forward fill', 'Linear interpolation', 'Seasonal profile', 'Diurnal-adjusted ffill']
fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
for ax, col in zip(axes, ['PM2.5', 'NO2', 'O3']):
    d = res[res.pollutant == col]
    for m, colr in zip(methods, SERIES):
        s = d[d.method == m]
        ax.plot(s['gap (h)'], s.MAE, color=colr, marker='o', ms=5, label=m)
    ax.set_xticks([1, 3, 6]); ax.set_xlabel('gap length (hours)'); ax.set_title(col); ax.set_ylim(bottom=0)
axes[0].set_ylabel('MAE of filled values (µg/m³)')
axes[0].legend(loc='upper left', fontsize=8)
fig.tight_layout(); fig.savefig(FIG / 'imputation_comparison.png'); plt.show()
""")

code(r"""
# Relative ranking over all pollutants: MAE as % of the forward-fill MAE
rel = res.pivot_table(index=['pollutant', 'gap (h)'], columns='method', values='MAE')
rel = rel.div(rel['Forward fill'], axis=0).mul(100).groupby(level='gap (h)').mean().round(1)
rel.rename_axis('mean MAE, % of forward fill')
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1])
