"""Builds notebooks/05_error_analysis.ipynb (Analysis E)."""
import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# 05 · Analysis E: error analysis

**Question.** *Where* and *when* do the models fail, and do all models fail in the same places?

The analysis uses the saved test-year predictions (Jul 2019 – Jun 2020) from `src/models/benchmark.py`; no model is refit. The main view is the **74 known stations**. The best model is chosen by **validation** RMSE, so the test year plays no part in selection.

It breaks errors down by:
1. pollution level (CPCB AQI categories);
2. season and month;
3. hour of day;
4. city;
5. sudden changes (hours when tomorrow differs sharply from today);
6. three named episodes: **Diwali 2019**, the **2019 stubble-burning season** in north India, and the **2020 COVID lockdown**.""")

code("""import pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
FIG = ROOT/'reports'/'figures'/'error_analysis'; FIG.mkdir(parents=True, exist_ok=True)
TAB = ROOT/'reports'/'tables'
SERIES = ['#257de0','#f47230','#00b894','#f2a600','#ee7fac','#008a17','#6a4ce2','#ec4647']
INK, INK2, GRID, BASE = '#191919', '#666666', '#e7e7e7', '#9a9a9a'
MODELS = ['DecisionTree','RandomForest','AdaBoost','HistGradientBoosting','XGBoost']
COLOR = dict(zip(MODELS, SERIES)); COLOR['persistence'] = BASE; COLOR['seasonal'] = '#c4c4c4'
plt.rcParams.update({'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': GRID, 'axes.axisbelow': True, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.titlecolor': INK, 'axes.titlesize': 12, 'font.size': 10,
                     'legend.frameon': False, 'figure.dpi': 110})

reg = pd.read_csv(TAB/'benchmark_regression.csv')
v = reg[(reg.eval_set=='val') & (reg.variant=='all features')].set_index('model').RMSE
BEST = v.idxmin()
print('validation RMSE:', v.round(2).to_dict()); print('best model (chosen on validation):', BEST)

tp = pd.read_parquet(ROOT/'reports'/'predictions'/'test_predictions.parquet')
tp['target_time'] = tp.Datetime + pd.Timedelta(hours=24)
tp = tp.rename(columns={'pred_persistence': 'pred_persistence', 'pred_seasonal': 'pred_seasonal'})
NAMES = ['persistence','seasonal'] + MODELS
for m in NAMES:
    tp[f'err_{m}'] = tp[f'pred_{m}'] - tp.y_pm25_t24
K = tp[tp.known_station == 1].copy()
print(f'{len(K):,} known-station test rows, {K.StationId.nunique()} stations, {K.City.nunique()} cities')""")

code("""def summarise(df, by, names=NAMES):
    g = df.groupby(by, observed=True)
    out = {f'RMSE {m}': g[f'err_{m}'].apply(lambda e: np.sqrt((e**2).mean())) for m in names}
    out['n'] = g.size(); out['mean actual'] = g.y_pm25_t24.mean()
    return pd.DataFrame(out)

def line_chart(tab, xlab, title, fname, names=('persistence', 'seasonal', *MODELS), xticks=None):
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for m in names:
        ax.plot(tab.index, tab[f'RMSE {m}'], color=COLOR[m], lw=2, ls='--' if m in ('persistence','seasonal') else '-',
                marker='o', ms=4, label=m)
    ax.set_xlabel(xlab); ax.set_ylabel('RMSE, µg/m³'); ax.set_title(title)
    if xticks is not None: ax.set_xticks(*xticks)
    ax.legend(ncol=4, fontsize=8)
    plt.tight_layout(); plt.savefig(FIG/fname, dpi=150); plt.show()""")

md("""## 1. Error by pollution level

The CPCB AQI categories for PM2.5 (µg/m³) are Good ≤30, Satisfactory 31–60, Moderate 61–90, Poor 91–120, Very Poor 121–250 and Severe >250. Mean error (**bias**) shows whether a model is systematically high or low in each band.""")
code("""bins = [-1, 30, 60, 90, 120, 250, np.inf]
labels = ['Good','Satisfactory','Moderate','Poor','Very Poor','Severe']
K['level'] = pd.cut(K.y_pm25_t24, bins, labels=labels)
lev = K.groupby('level', observed=True)
bias = pd.DataFrame({m: lev[f'err_{m}'].mean() for m in ['persistence'] + MODELS})
mae = pd.DataFrame({m: lev[f'err_{m}'].apply(lambda e: e.abs().mean()) for m in ['persistence'] + MODELS})
bias.insert(0, 'share of hours', lev.size() / len(K))
print('Bias (prediction − actual), µg/m³'); display(bias.round(2))
print('MAE, µg/m³'); display(mae.round(1))
fig, ax = plt.subplots(figsize=(8.5, 3.6)); x = np.arange(len(labels)); names = ['persistence'] + MODELS; w = 0.8/len(names)
for i, m in enumerate(names):
    ax.bar(x + (i - len(names)/2 + 0.5)*w, bias[m], w*0.9, color=COLOR[m], label=m)
ax.axhline(0, color=INK2, lw=1); ax.set_xticks(x, labels); ax.grid(axis='x', visible=False)
ax.set_ylabel('mean error, µg/m³'); ax.set_title('Bias by actual pollution level (test, known stations)')
ax.legend(ncol=3, fontsize=8); plt.tight_layout(); plt.savefig(FIG/'bias_by_level.png', dpi=150); plt.show()""")

code("""fig, ax = plt.subplots(figsize=(5.5, 5))
s = K.sample(200_000, random_state=0)
hb = ax.hexbin(s.y_pm25_t24, s[f'pred_{BEST}'], gridsize=70, extent=(0, 500, 0, 500), bins='log', cmap='Blues', mincnt=1)
ax.plot([0, 500], [0, 500], color=INK2, lw=1, ls='--'); ax.set_xlim(0, 500); ax.set_ylim(0, 500)
ax.set_xlabel('actual PM2.5 at t+24 h'); ax.set_ylabel(f'{BEST} forecast'); ax.set_title('Forecast vs actual (log-density)')
plt.colorbar(hb, ax=ax, label='rows (log)'); plt.tight_layout(); plt.savefig(FIG/'pred_vs_actual.png', dpi=150); plt.show()""")

md("## 2. Season and month")
code("""K['tmonth'] = K.target_time.dt.to_period('M')
mon = summarise(K, 'tmonth'); mon.index = mon.index.strftime('%b %y')
display(mon.round(1))
line_chart(mon, 'target month', 'RMSE by month (test, known stations)', 'rmse_by_month.png')
season = K.target_time.dt.month.map({12:'Winter (Dec–Feb)',1:'Winter (Dec–Feb)',2:'Winter (Dec–Feb)',3:'Pre-monsoon (Mar–May)',
    4:'Pre-monsoon (Mar–May)',5:'Pre-monsoon (Mar–May)',6:'Monsoon (Jun–Sep)',7:'Monsoon (Jun–Sep)',8:'Monsoon (Jun–Sep)',
    9:'Monsoon (Jun–Sep)',10:'Post-monsoon (Oct–Nov)',11:'Post-monsoon (Oct–Nov)'})
sea = summarise(K, season)
sea['skill of best vs persistence'] = 1 - sea[f'RMSE {BEST}'] / sea['RMSE persistence']
sea.round(2)""")

md("## 3. Hour of day")
code("""hr = summarise(K, K.target_time.dt.hour)
line_chart(hr, 'hour of target time (IST)', 'RMSE by hour of day', 'rmse_by_hour.png', xticks=(range(0, 24, 3),))
hr[['RMSE persistence', f'RMSE {BEST}', 'mean actual']].round(1).T""")

md("## 4. City")
code("""city = summarise(K, 'City', names=['persistence', BEST])
city['skill vs persistence'] = 1 - city[f'RMSE {BEST}'] / city['RMSE persistence']
city = city.sort_values(f'RMSE {BEST}')
display(city.round(2))
fig, ax = plt.subplots(figsize=(8, 0.32*len(city) + 1))
y = np.arange(len(city))
ax.hlines(y, city[f'RMSE {BEST}'], city['RMSE persistence'], color=GRID, lw=3)
ax.scatter(city['RMSE persistence'], y, color=BASE, s=40, label='persistence', zorder=3)
ax.scatter(city[f'RMSE {BEST}'], y, color=COLOR[BEST], s=40, label=BEST, zorder=3)
ax.set_yticks(y, city.index, fontsize=8); ax.grid(axis='y', visible=False); ax.set_xlabel('RMSE, µg/m³')
ax.set_title(f'RMSE by city: {BEST} vs persistence'); ax.legend(fontsize=8, loc='lower right')
plt.tight_layout(); plt.savefig(FIG/'rmse_by_city.png', dpi=150); plt.show()
city.to_csv(TAB/'error_by_city.csv')""")

md("""## 5. Sudden changes

Persistence is hard to beat when tomorrow resembles today. The useful question is how each model does when the next 24 h bring a **large change**. Here |actual(t+24) − PM2.5(t)| is binned, with PM2.5 at t taken from the persistence forecast.""")
code("""chg = (K.y_pm25_t24 - K.pred_persistence).abs()
K['change'] = pd.cut(chg, [-1, 10, 25, 50, 100, np.inf], labels=['<10','10–25','25–50','50–100','>100'])
ch = summarise(K, 'change', names=['persistence'] + MODELS)
ch['share'] = ch.n / len(K)
display(ch.round(2))
fig, ax = plt.subplots(figsize=(8, 3.5)); x = np.arange(len(ch)); names = ['persistence'] + MODELS; w = 0.8/len(names)
for i, m in enumerate(names):
    ax.bar(x + (i - len(names)/2 + 0.5)*w, ch[f'RMSE {m}'], w*0.9, color=COLOR[m], label=m)
ax.set_xticks(x, ch.index); ax.set_xlabel('|change over the next 24 h|, µg/m³'); ax.set_ylabel('RMSE')
ax.grid(axis='x', visible=False); ax.legend(ncol=3, fontsize=8); ax.set_title('Error grows with the size of the change')
plt.tight_layout(); plt.savefig(FIG/'rmse_by_change.png', dpi=150); plt.show()""")

md("""## 6. Episodes

| Episode | Window (target time) | Scope |
|---|---|---|
| Diwali 2019 (27 Oct) | 24 Oct – 3 Nov 2019 | all cities |
| Stubble burning 2019 | 15 Oct – 30 Nov 2019 | Indo-Gangetic plain cities: Delhi, Gurugram, Lucknow, Patna, Chandigarh, Amritsar |
| COVID lockdown | 25 Mar – 31 May 2020 | all cities |""")
code("""IGP = ['Delhi','Gurugram','Lucknow','Patna','Chandigarh','Amritsar']
t = K.target_time
episodes = {
    'Diwali 2019': t.between('2019-10-24', '2019-11-03 23:00'),
    'Stubble 2019 (IGP cities)': t.between('2019-10-15', '2019-11-30 23:00') & K.City.isin(IGP),
    'COVID lockdown 2020': t.between('2020-03-25', '2020-05-31 23:00'),
    'Rest of year (outside 15 Oct–30 Nov and lockdown)': ~(t.between('2019-10-15', '2019-11-30 23:00') | t.between('2020-03-25', '2020-05-31 23:00')),
}
rows = []
for name, m in episodes.items():
    d = K[m]
    r = {'episode': name, 'n': len(d), 'mean actual': d.y_pm25_t24.mean()}
    for mm in ['persistence','seasonal'] + MODELS:
        r[f'RMSE {mm}'] = np.sqrt((d[f'err_{mm}']**2).mean()); r[f'bias {mm}'] = d[f'err_{mm}'].mean()
    rows.append(r)
ep = pd.DataFrame(rows).set_index('episode')
ep.to_csv(TAB/'error_by_episode.csv')
display(ep[['n','mean actual'] + [f'RMSE {m}' for m in ['persistence','seasonal'] + MODELS]].round(1))
display(ep[[f'bias {m}' for m in ['persistence','seasonal'] + MODELS]].round(1))""")

code("""# Delhi city-mean around Diwali and the stubble peak: actual vs forecasts
d = K[(K.City == 'Delhi') & K.target_time.between('2019-10-10', '2019-11-20')]
g = d.groupby('target_time')[['y_pm25_t24', 'pred_persistence', f'pred_{BEST}', 'pred_seasonal']].mean().rolling(3, center=True).mean()
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(g.index, g.y_pm25_t24, color=INK, lw=2, label='actual')
ax.plot(g.index, g.pred_persistence, color=BASE, lw=1.5, ls='--', label='persistence')
ax.plot(g.index, g.pred_seasonal, color='#c4c4c4', lw=1.5, ls=':', label='seasonal')
ax.plot(g.index, g[f'pred_{BEST}'], color=COLOR[BEST], lw=2, label=BEST)
ax.axvline(pd.Timestamp('2019-10-27 20:00'), color=SERIES[7], lw=1); ax.text(pd.Timestamp('2019-10-27 22:00'), ax.get_ylim()[1]*0.95, 'Diwali night', color=INK2, fontsize=8)
ax.set_ylabel('PM2.5, µg/m³ (Delhi station mean)'); ax.legend(ncol=1, fontsize=8, loc='upper left')
ax.set_title('Delhi, Oct–Nov 2019: persistence lags spikes by a day; the model damps them')
plt.tight_layout(); plt.savefig(FIG/'delhi_diwali_stubble.png', dpi=150); plt.show()""")

code("""# COVID: weekly city-mean across all known stations
d = K[K.target_time.between('2020-02-01', '2020-06-30 23:00')]
g = d.set_index('target_time')[['y_pm25_t24', 'pred_persistence', 'pred_seasonal', f'pred_{BEST}']].resample('D').mean()
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.plot(g.index, g.y_pm25_t24, color=INK, lw=2, label='actual')
ax.plot(g.index, g.pred_seasonal, color='#c4c4c4', lw=1.5, ls=':', label='seasonal (pre-2019 climatology)')
ax.plot(g.index, g[f'pred_{BEST}'], color=COLOR[BEST], lw=2, label=BEST)
ax.axvspan(pd.Timestamp('2020-03-25'), pd.Timestamp('2020-05-31'), color=GRID, alpha=0.6, lw=0)
ax.text(pd.Timestamp('2020-03-27'), ax.get_ylim()[1]*0.92, 'national lockdown', color=INK2, fontsize=8)
ax.set_ylabel('PM2.5, µg/m³ (daily mean, known stations)'); ax.legend(fontsize=8, loc='upper right')
ax.set_title('COVID lockdown: the model follows the drop through recent lags but stays ~13 µg/m³ high; climatology misses it')
plt.tight_layout(); plt.savefig(FIG/'covid_lockdown.png', dpi=150); plt.show()""")

md("## 7. New stations: same patterns?")
code("""N = tp[tp.known_station == 0]
rows = {m: {'RMSE known': np.sqrt((K[f'err_{m}']**2).mean()), 'RMSE new': np.sqrt((N[f'err_{m}']**2).mean()),
            'bias known': K[f'err_{m}'].mean(), 'bias new': N[f'err_{m}'].mean()} for m in NAMES}
kn = pd.DataFrame(rows).T
kn['mean actual known'], kn['mean actual new'] = K.y_pm25_t24.mean(), N.y_pm25_t24.mean()
kn.round(2)""")

md("## 8. Findings\n\n_(Written after the run.)_")

nb = nbf.v4.new_notebook(); nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, r"d:\ML Project\notebooks\05_error_analysis.ipynb")
print("written", len(C), "cells")
