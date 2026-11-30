"""Generate notebooks/02_eda.ipynb from cell sources below."""
import sys
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 02 · Exploratory Data Analysis — CPCB hourly station data

This notebook explores the **full** CPCB `station_hour` table (2.59M rows), before any cleaning or sampling. Its purpose is to describe the data and expose problems; every treatment decision (target, horizon, fault thresholds, imputation) is taken *after* this, with the evidence below.

**Sections**
1. Overview: stations, cities, time span, sampling frequency
2. Coverage over time
3. Units, ranges and faulty readings
4. Missingness patterns
5. Temporal patterns: seasonal, diurnal, weekly, Diwali, COVID-19
6. Spatial structure
7. Target candidates and class balance
8. Persistence: how predictable is PM2.5 from its own past?
9. Correlation between pollutants
""")

code(r"""
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
RAW, EXT = ROOT / 'data' / 'raw' / 'cpcb', ROOT / 'data' / 'external'
FIG = ROOT / 'reports' / 'figures' / 'eda'
FIG.mkdir(parents=True, exist_ok=True)
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 40)

# Chart style: validated categorical palette, recessive grid, thin marks
SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
SEQ = LinearSegmentedColormap.from_list('seq', ['#ffffff', '#cce3fd', '#84b9f3', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'])
DIV = LinearSegmentedColormap.from_list('div', ['#0e3d7e', '#338ced', '#efefef', '#f08283', '#b3292a'])
mpl.rcParams.update({
    'font.family': 'Segoe UI', 'font.size': 9, 'text.color': INK,
    'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'axes.titlesize': 11, 'axes.titleweight': 'semibold', 'axes.titlelocation': 'left',
    'lines.linewidth': 2, 'axes.prop_cycle': mpl.cycler(color=SERIES),
    'legend.frameon': False, 'figure.dpi': 110, 'savefig.dpi': 130, 'savefig.bbox': 'tight',
})
def save(fig, name):
    fig.savefig(FIG / f'{name}.png')

POLL = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene']
SEASON = {12: 'Winter', 1: 'Winter', 2: 'Winter', 3: 'Summer', 4: 'Summer', 5: 'Summer',
          6: 'Monsoon', 7: 'Monsoon', 8: 'Monsoon', 9: 'Monsoon', 10: 'Post-monsoon', 11: 'Post-monsoon'}
SEASONS = ['Winter', 'Summer', 'Monsoon', 'Post-monsoon']
""")

code(r"""
h = pd.read_csv(RAW / 'station_hour.csv', parse_dates=['Datetime'], dtype={'AQI_Bucket': 'string'}, low_memory=False)
st = pd.read_csv(RAW / 'stations.csv')
geo = pd.read_csv(EXT / 'stations_geo.csv')
h = h.merge(st[['StationId', 'City', 'State']], on='StationId', how='left')
h = h.sort_values(['StationId', 'Datetime']).reset_index(drop=True)
h['year'], h['month'], h['hour'], h['dow'] = h.Datetime.dt.year, h.Datetime.dt.month, h.Datetime.dt.hour, h.Datetime.dt.day_of_week
h['season'] = h.month.map(SEASON)
print(f'{len(h):,} rows | {h.StationId.nunique()} stations | {h.City.nunique()} cities | {h.State.nunique()} states')
print(f'{h.Datetime.min()} -> {h.Datetime.max()} (IST)')
""")

md("## 1 · Overview: stations, cities, time span, sampling frequency")

code(r"""
dup = h.duplicated(['StationId', 'Datetime']).sum()
step = h.groupby('StationId').Datetime.diff().value_counts().head(4)
empty = h[POLL].isna().all(axis=1).mean()
span = h.groupby('StationId').Datetime.agg(first='min', last='max', rows='size')
span['expected_hours'] = ((span['last'] - span['first']) / pd.Timedelta(hours=1)).astype(int) + 1
span['timestamp_completeness'] = span.rows / span.expected_hours
print(f'duplicate (StationId, Datetime) rows: {dup}')
print(f'rows where every pollutant is empty: {empty:.1%}')
print('\nstep between consecutive rows of a station:'); print(step.to_string())
print(f"\ntimestamp grid completeness per station: min {span.timestamp_completeness.min():.3f}, median {span.timestamp_completeness.median():.3f}")
print('\nnew stations by first year of data:'); print(span['first'].dt.year.value_counts().sort_index().to_string())
""")

code(r"""
city = (h.groupby('City').agg(state=('State', 'first'), stations=('StationId', 'nunique'), rows=('StationId', 'size'),
                              first=('Datetime', 'min'), last=('Datetime', 'max'), pm25_mean=('PM2.5', 'mean'))
          .sort_values('rows', ascending=False))
city['share_of_rows'] = (city.rows / city.rows.sum()).round(3)
city.round({'pm25_mean': 1, 'share_of_rows': 3})
""")

md("## 2 · Coverage over time — share of hours with a PM2.5 reading, per station and month")

code(r"""
h['ym'] = h.Datetime.dt.to_period('M')
cnt = h.groupby(['StationId', 'ym'])['PM2.5'].count().unstack(fill_value=0)
hours = pd.Series([p.days_in_month * 24 for p in cnt.columns], index=cnt.columns)
cov = (cnt / hours).clip(upper=1)
order = st.set_index('StationId').loc[cov.index].sort_values(['City']).index
cov = cov.loc[order]
fig, ax = plt.subplots(figsize=(11, 15))
im = ax.imshow(cov.values, aspect='auto', cmap=SEQ, vmin=0, vmax=1, interpolation='nearest')
ax.grid(False)
cities = st.set_index('StationId').City
ax.set_yticks(range(len(cov))); ax.set_yticklabels([f'{s}  {cities[s]}' for s in cov.index], fontsize=6)
xt = [i for i, p in enumerate(cov.columns) if p.month == 1]
ax.set_xticks(xt); ax.set_xticklabels([cov.columns[i].year for i in xt])
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01); cb.set_label('share of hours with PM2.5'); cb.outline.set_visible(False)
ax.set_title('PM2.5 data coverage by station and month')
save(fig, '02_coverage_heatmap'); plt.show()
""")

md("## 3 · Units, ranges and faulty readings\n\nUnits (CPCB convention): all pollutants in µg/m³ except **CO in mg/m³**. NOx is reported by CPCB in ppb.")

code(r"""
q = h[POLL].describe(percentiles=[.01, .5, .99, .999]).T
q['negatives'] = (h[POLL] < 0).sum()
q['zeros'] = (h[POLL] == 0).sum()
q.round(2)
""")

code(r"""
both = h[['PM2.5', 'PM10']].dropna()
print(f"PM2.5 > PM10 (physically impossible, PM2.5 is a subset of PM10): {(both['PM2.5'] > both['PM10']).mean():.2%} of {len(both):,} rows with both")
for col, cap in [('PM2.5', 1000), ('PM10', 1000), ('CO', 50), ('SO2', 500), ('O3', 500)]:
    print(f'{col} above {cap}: {(h[col] > cap).sum():,} rows')
""")

md("### Flat-lines (sensor stuck on one value)\nA run = consecutive rows of one station with exactly the same value.")

code(r"""
def run_lengths(df, col):
    s, sid = df[col], df.StationId
    new = (s != s.shift()) | (sid != sid.shift()) | s.isna()
    rid = new.cumsum()
    return rid.map(rid.value_counts()).where(s.notna(), 0)

flat = []
for c in ['PM2.5', 'PM10', 'NO2', 'CO', 'SO2', 'O3']:
    L = run_lengths(h, c)
    n = h[c].notna().sum()
    top = h.loc[L >= 24, c].value_counts().head(3).round(2).to_dict()
    flat.append({'pollutant': c, 'rows in runs >= 6h': int((L >= 6).sum()), 'share >= 6h': round((L >= 6).sum() / n, 4),
                 'rows in runs >= 24h': int((L >= 24).sum()), 'longest run (h)': int(L.max()), 'most common stuck values': top})
pd.DataFrame(flat)
""")

md("### Isolated spikes vs genuine episodes\nAn *isolated spike* is an hour > 3× both neighbours and > 100 µg/m³ above them. A genuine episode (e.g. Diwali) rises and decays over many hours.")

code(r"""
def isolated_spikes(df, col, ratio=3, jump=100):
    s = df[col]
    prev = s.shift().where(df.StationId.eq(df.StationId.shift()))
    nxt = s.shift(-1).where(df.StationId.eq(df.StationId.shift(-1)))
    nb = pd.concat([prev, nxt], axis=1).max(axis=1)
    return (s > ratio * nb) & (s - nb > jump) & prev.notna() & nxt.notna()

for c in ['PM2.5', 'PM10']:
    f = isolated_spikes(h, c)
    print(f'{c}: {f.sum():,} isolated spikes ({f.mean():.4%} of rows)')
spk = isolated_spikes(h, 'PM2.5')
ex = h.loc[spk].sort_values('PM2.5', ascending=False).iloc[0]

fig, axes = plt.subplots(1, 2, figsize=(12, 3.4), sharey=False)
w = h[(h.StationId == ex.StationId) & h.Datetime.between(ex.Datetime - pd.Timedelta('36h'), ex.Datetime + pd.Timedelta('36h'))]
axes[0].plot(w.Datetime, w['PM2.5'], color=SERIES[0]); axes[0].set_title(f'Isolated spike: {ex.StationId} ({ex.City})')
d = h[(h.StationId == 'DL002') & h.Datetime.between('2018-11-05', '2018-11-11')]
axes[1].plot(d.Datetime, d['PM2.5'], color=SERIES[1]); axes[1].set_title('Genuine episode: Diwali 2018, Anand Vihar (Delhi)')
for a in axes:
    a.set_ylabel('PM2.5 (µg/m³)'); a.tick_params(axis='x', labelrotation=30)
fig.tight_layout(); save(fig, '03_spike_vs_episode'); plt.show()
""")

md("## 4 · Missingness patterns")

code(r"""
miss_year = h.groupby('year')[POLL].apply(lambda d: d.isna().mean() * 100).T
avail_st = h.groupby('StationId')[POLL].apply(lambda d: d.notna().mean())
never = (avail_st == 0).sum().rename('stations never reporting')
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={'width_ratios': [1, 2.2]})
im = axes[0].imshow(miss_year.values, cmap=SEQ, vmin=0, vmax=100, aspect='auto'); axes[0].grid(False)
axes[0].set_yticks(range(len(POLL))); axes[0].set_yticklabels(POLL); axes[0].set_xticks(range(len(miss_year.columns))); axes[0].set_xticklabels(miss_year.columns)
for i in range(miss_year.shape[0]):
    for j in range(miss_year.shape[1]):
        v = miss_year.values[i, j]; axes[0].text(j, i, f'{v:.0f}', ha='center', va='center', fontsize=7, color='white' if v > 55 else INK)
axes[0].set_title('% missing by pollutant and year')
im2 = axes[1].imshow(avail_st.T.values, cmap=SEQ, vmin=0, vmax=1, aspect='auto', interpolation='nearest'); axes[1].grid(False)
axes[1].set_yticks(range(len(POLL))); axes[1].set_yticklabels(POLL); axes[1].set_xticks([])
axes[1].set_xlabel('stations (110)'); axes[1].set_title('Share of hours reported, per station')
cb = fig.colorbar(im2, ax=axes[1], fraction=0.03, pad=0.01); cb.outline.set_visible(False)
fig.tight_layout(); save(fig, '04_missing_year_station'); plt.show()
never.to_frame().T
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.2), sharey=True)
for c, col in zip(['PM2.5', 'PM10', 'O3'], SERIES):
    axes[0].plot(range(1, 13), h.groupby('month')[c].apply(lambda x: x.isna().mean() * 100), color=col, label=c, marker='o', ms=4)
    axes[1].plot(range(24), h.groupby('hour')[c].apply(lambda x: x.isna().mean() * 100), color=col, label=c)
axes[0].set_xticks(range(1, 13)); axes[0].set_xlabel('month'); axes[0].set_ylabel('% missing'); axes[0].set_title('Missingness by month')
axes[1].set_xlabel('hour of day (IST)'); axes[1].set_title('Missingness by hour'); axes[1].legend(loc='upper right')
fig.tight_layout(); save(fig, '04_missing_month_hour'); plt.show()
""")

md("### Is missingness informative?\nIf sensors fail during high pollution, the hour *before* a gap should be dirtier than a typical hour.")

code(r"""
s = h['PM2.5']
same = h.StationId.eq(h.StationId.shift())
prev = s.shift().where(same)
gap_start = s.isna() & prev.notna()
print(f'median PM2.5 in the hour before a gap starts: {prev[gap_start].median():.1f}  vs all hours: {s.median():.1f}')
print(f'mean   PM2.5 in the hour before a gap starts: {prev[gap_start].mean():.1f}  vs all hours: {s.mean():.1f}')
dec = pd.qcut(h['PM10'], 10)
r = h.groupby(dec, observed=True)['PM2.5'].apply(lambda x: x.isna().mean() * 100).round(1)
print('\n% of PM2.5 missing, by PM10 decile (rows where PM10 present):'); print(r.to_string())
""")

code(r"""
isn = s.isna()
gid = ((isn != isn.shift()) | ~same).cumsum()
gl = gid[isn].value_counts()
lab = ['1 h', '2–3 h', '4–6 h', '7–24 h', '1–7 days', '> 7 days']
b = pd.cut(gl, [0, 1, 3, 6, 24, 24 * 7, np.inf], labels=lab)
gaps = pd.DataFrame({'gaps': b.value_counts().reindex(lab), 'missing hours': gl.groupby(b, observed=False).sum().reindex(lab)})
gaps['share of missing hours'] = (gaps['missing hours'] / gaps['missing hours'].sum()).round(3)
print('PM2.5 gap lengths (within rows that exist):')
gaps
""")

md("## 5 · Temporal patterns")

code(r"""
show = ['Delhi', 'Lucknow', 'Kolkata', 'Ahmedabad', 'Mumbai', 'Bengaluru', 'Chennai']
fig, ax = plt.subplots(figsize=(9, 3.8))
for c, col in zip(show, SERIES):
    m = h[h.City == c].groupby('month')['PM2.5'].mean()
    ax.plot(m.index, m.values, color=col, label=c, marker='o', ms=4)
ax.set_xticks(range(1, 13)); ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
ax.set_ylabel('mean PM2.5 (µg/m³)'); ax.set_title('Seasonal cycle of PM2.5 by city')
ax.legend(ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.12))
save(fig, '05_seasonal_by_city'); plt.show()
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
for se, col in zip(SEASONS, SERIES):
    d = h[h.season == se]
    axes[0].plot(range(24), d.groupby('hour')['PM2.5'].mean(), color=col, label=se)
    axes[1].plot(range(24), d.groupby('hour')['O3'].mean(), color=col, label=se)
axes[0].set_title('Diurnal cycle — PM2.5'); axes[0].set_ylabel('µg/m³')
axes[1].set_title('Diurnal cycle — O3 (photochemical, peaks in the afternoon)'); axes[1].set_ylabel('µg/m³')
for a in axes: a.set_xlabel('hour of day (IST)'); a.set_xticks(range(0, 24, 3))
axes[0].legend(loc='upper center')
fig.tight_layout(); save(fig, '05_diurnal'); plt.show()
""")

code(r"""
dow = h.groupby('dow')[['PM2.5', 'NO2', 'CO']].mean()
(dow / dow.mean() * 100).round(1).rename(index=dict(enumerate(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']))).T.rename_axis('index (mean = 100)')
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
dl = h[h.City == 'Delhi']
for y, col in zip(range(2015, 2020), SERIES):
    dw = {2015: '2015-11-11', 2016: '2016-10-30', 2017: '2017-10-19', 2018: '2018-11-07', 2019: '2019-10-27'}[y]
    t0 = pd.Timestamp(dw)
    w = dl[dl.Datetime.between(t0 - pd.Timedelta('3D'), t0 + pd.Timedelta('4D'))]
    m = w.groupby('Datetime')['PM2.5'].mean()
    axes[0].plot((m.index - t0) / pd.Timedelta('1D'), m.values, color=col, label=str(y))
axes[0].axvline(0.83, color=AXIS, lw=1, ls='--'); axes[0].text(0.9, axes[0].get_ylim()[1] * 0.92, 'Diwali night', color=INK2, fontsize=8)
axes[0].set_xlabel('days from Diwali (midnight)'); axes[0].set_ylabel('Delhi mean PM2.5 (µg/m³)'); axes[0].set_title('Diwali firecracker spike, Delhi'); axes[0].legend()
for y, col in zip([2019, 2020], [SERIES[6], SERIES[1]]):
    d = dl[(dl.year == y) & (dl.month <= 6)].groupby(dl.Datetime.dt.dayofyear)['PM2.5'].mean().rolling(7, center=True).mean()
    axes[1].plot(d.index, d.values, color=col, label=str(y))
axes[1].axvline(85, color=AXIS, lw=1, ls='--'); axes[1].text(87, axes[1].get_ylim()[1] * 0.92, 'lockdown 25 Mar 2020', color=INK2, fontsize=8)
axes[1].set_xlabel('day of year'); axes[1].set_title('COVID-19 lockdown, Delhi (7-day mean PM2.5)'); axes[1].legend()
fig.tight_layout(); save(fig, '05_diwali_covid'); plt.show()
""")

code(r"""
yr = h.pivot_table(index='City', columns='year', values='PM2.5', aggfunc='mean').round(0)
yr.loc[show]
""")

md("## 6 · Spatial structure\nHow similar are stations in the same city vs different cities? (daily-mean PM2.5 correlation)")

code(r"""
daily = h.groupby(['StationId', h.Datetime.dt.date])['PM2.5'].mean().unstack(0)
C = daily.corr(min_periods=100)
C.index.name, C.columns.name = 'a', 'b'
g = geo.set_index('StationId')
pairs = C.where(np.triu(np.ones(C.shape, dtype=bool), 1)).stack().rename('r').reset_index()
pairs.columns = ['a', 'b', 'r']
pairs['same_city'] = g.loc[pairs.a, 'City'].values == g.loc[pairs.b, 'City'].values
la1, lo1, la2, lo2 = [np.radians(g.loc[pairs[k], c].values) for k, c in [('a', 'lat'), ('a', 'lon'), ('b', 'lat'), ('b', 'lon')]]
pairs['km'] = 2 * 6371 * np.arcsin(np.sqrt(np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2))
print(pairs.groupby('same_city').r.describe().round(2))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for flag, col, lab in [(False, SERIES[0], 'different city'), (True, SERIES[1], 'same city')]:
    p = pairs[pairs.same_city == flag]
    axes[0].scatter(p.km + 1, p.r, s=9, color=col, alpha=0.5, label=lab, edgecolors='none')
axes[0].set_xscale('log'); axes[0].set_xlabel('distance between stations (km, log)'); axes[0].set_ylabel('correlation of daily PM2.5')
axes[0].set_title('Station-pair correlation vs distance'); axes[0].legend(loc='lower left', markerscale=2)
mean_st = h.groupby('StationId')['PM2.5'].mean()
gg = g.loc[mean_st.index]
sc = axes[1].scatter(gg.lon, gg.lat, c=mean_st.values, cmap=SEQ, vmin=0, s=40, edgecolors='white', linewidths=0.8)
cb = fig.colorbar(sc, ax=axes[1], fraction=0.04, pad=0.01); cb.set_label('mean PM2.5 (µg/m³)'); cb.outline.set_visible(False)
axes[1].set_xlabel('longitude'); axes[1].set_ylabel('latitude'); axes[1].set_title('Station mean PM2.5'); axes[1].set_aspect('equal')
fig.tight_layout(); save(fig, '06_spatial'); plt.show()
""")

md("""
## 7 · Target candidates and class balance

CPCB AQI categories: Good 0–50 · Satisfactory 51–100 · Moderate 101–200 · **Poor 201–300 · Very Poor 301–400 · Severe 401–500**.
The CPCB AQI is computed from **24-hour averages** (8-hour max for CO and O3) of the pollutant sub-indices, so it is smooth by construction and is a deterministic function of the pollutants — see the leakage notes in the brief.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
x = h['PM2.5'].dropna(); x = x[x > 0]
axes[0].hist(np.log10(x), bins=80, color=SERIES[0], edgecolor='white', linewidth=0.3)
axes[0].set_xticks(np.log10([1, 10, 30, 60, 100, 250, 1000])); axes[0].set_xticklabels([1, 10, 30, 60, 100, 250, 1000])
axes[0].set_xlabel('PM2.5 (µg/m³, log scale)'); axes[0].set_ylabel('hours'); axes[0].set_title('PM2.5 distribution (hourly)')
order = ['Good', 'Satisfactory', 'Moderate', 'Poor', 'Very Poor', 'Severe']
vc = h.AQI_Bucket.value_counts().reindex(order)
axes[1].bar(order, vc.values, color=[SERIES[0]] * 3 + [SERIES[7]] * 3, width=0.7)
for i, v in enumerate(vc.values): axes[1].text(i, v, f'{v / vc.sum():.1%}', ha='center', va='bottom', fontsize=8, color=INK2)
axes[1].set_title('AQI category balance (hours with AQI)'); axes[1].set_ylabel('hours')
fig.tight_layout(); save(fig, '07_target_distributions'); plt.show()
print(f"PM2.5 skewness: {h['PM2.5'].skew():.2f}  | log1p skewness: {np.log1p(h['PM2.5'].clip(lower=0)).skew():.2f}")
print(f"AQI present: {h.AQI.notna().mean():.1%} of rows;  'Poor or worse' (AQI > 200): {(h.AQI > 200).sum() / h.AQI.notna().sum():.1%} of AQI hours")
""")

code(r"""
poor = h[h.AQI.notna()].assign(poor=lambda d: d.AQI > 200).pivot_table(index='City', columns='season', values='poor', aggfunc='mean')[SEASONS]
(poor * 100).round(1).loc[show + [c for c in poor.index if c not in show]].rename_axis('% of hours Poor or worse')
""")

code(r"""
def lag1_ac(col):
    return h.groupby('StationId')[col].apply(lambda x: x.autocorr(1)).median()
print(f"median lag-1h autocorrelation   PM2.5: {lag1_ac('PM2.5'):.3f}   AQI: {lag1_ac('AQI'):.3f}")
dd = h.groupby('StationId')[['PM2.5', 'AQI']].diff().abs()
print(f"median |hour-to-hour change| as % of level   PM2.5: {(dd['PM2.5'] / h['PM2.5']).median():.1%}   AQI: {(dd['AQI'] / h['AQI']).median():.1%}")
""")

md("## 8 · Persistence: how predictable is PM2.5 from its own past?\nThe brief requires every model to beat a persistence baseline. This shows how strong that baseline is at different horizons.")

code(r"""
lags = list(range(1, 73)) + [96, 120, 144, 168]
acf = {}
for sid, gdf in h.groupby('StationId'):
    s_ = gdf.set_index('Datetime')['PM2.5'].asfreq('h')
    if s_.notna().sum() >= 2000:
        acf[sid] = [s_.autocorr(l) for l in lags]
acf = pd.DataFrame(acf, index=lags)
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.fill_between(acf.index, acf.quantile(0.25, axis=1), acf.quantile(0.75, axis=1), color=SERIES[0], alpha=0.18, linewidth=0, label='IQR across stations')
ax.plot(acf.index, acf.median(axis=1), color=SERIES[0], label='median station')
ax.set_xticks([1, 6, 12, 24, 48, 72, 96, 120, 144, 168]); ax.set_xlabel('lag (hours)'); ax.set_ylabel('autocorrelation')
ax.set_title(f'PM2.5 autocorrelation ({acf.shape[1]} stations)'); ax.legend(loc='upper right'); ax.set_ylim(0, 1)
save(fig, '08_acf'); plt.show()
""")

code(r"""
base = h[['StationId', 'Datetime', 'PM2.5', 'AQI']]
rows = []
for H in [1, 3, 6, 12, 24, 48]:
    fut = base.assign(Datetime=base.Datetime - pd.Timedelta(hours=H))
    m = base.merge(fut, on=['StationId', 'Datetime'], suffixes=('', '_fut'))
    for col in ['PM2.5', 'AQI']:
        v = m[[col, col + '_fut']].dropna()
        err = v[col + '_fut'] - v[col]
        rows.append({'target': col, 'horizon (h)': H, 'n': len(v), 'MAE': err.abs().mean(), 'RMSE': np.sqrt((err ** 2).mean()),
                     'R2': 1 - (err ** 2).sum() / ((v[col + '_fut'] - v[col + '_fut'].mean()) ** 2).sum()})
pers = pd.DataFrame(rows)
dm = h.groupby(['StationId', h.Datetime.dt.normalize()])['PM2.5'].mean().rename('pm').reset_index()
nxt = dm.assign(Datetime=dm.Datetime - pd.Timedelta('1D'))
md_ = dm.merge(nxt, on=['StationId', 'Datetime'], suffixes=('', '_fut')).dropna()
e = md_.pm_fut - md_.pm
pers.loc[len(pers)] = {'target': 'PM2.5 daily mean', 'horizon (h)': 24, 'n': len(md_), 'MAE': e.abs().mean(), 'RMSE': np.sqrt((e ** 2).mean()),
                       'R2': 1 - (e ** 2).sum() / ((md_.pm_fut - md_.pm_fut.mean()) ** 2).sum()}
print('Persistence baseline: forecast(t + H) = value(t)')
pers.round(3)
""")

md("## 9 · Correlation between pollutants (Spearman, hourly)")

code(r"""
cs = h[POLL].sample(400_000, random_state=0).corr(method='spearman', min_periods=10_000)
fig, ax = plt.subplots(figsize=(6.4, 5.4))
im = ax.imshow(cs.values, cmap=DIV, vmin=-1, vmax=1); ax.grid(False)
ax.set_xticks(range(len(POLL))); ax.set_xticklabels(POLL, rotation=45, ha='right'); ax.set_yticks(range(len(POLL))); ax.set_yticklabels(POLL)
for i in range(len(POLL)):
    for j in range(len(POLL)):
        ax.text(j, i, f'{cs.values[i, j]:.2f}', ha='center', va='center', fontsize=6.5, color='white' if abs(cs.values[i, j]) > 0.6 else INK)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.outline.set_visible(False)
ax.set_title('Spearman correlation between pollutants')
save(fig, '09_pollutant_corr'); plt.show()
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1], len(cells), "cells")
