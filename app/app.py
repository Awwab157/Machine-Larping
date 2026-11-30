"""PM2.5 early-warning app: 24 h-ahead forecasts from the five trained models.

Run from the project root:
    .venv\\Scripts\\streamlit run app\\app.py
"""
import datetime as dt
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backend as B  # noqa: E402

st.set_page_config(page_title="PM2.5 early warning", page_icon="🌫️", layout="wide")

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
COLOR = dict(zip(B.MODEL_NAMES, SERIES)) | {"persistence": "#9a9a9a", "seasonal": "#c4c4c4", "actual": "#191919"}
FIRST, LAST = dt.date(2019, 1, 2), dt.date(2020, 6, 30)


# ---------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading the trained models…")
def models():
    return B.load_models()


@st.cache_resource
def explainer(name):
    import shap
    return shap.TreeExplainer(models()["reg"][name])


@st.cache_data
def stations():
    return B.stations()


@st.cache_data(show_spinner="Running the models for this station…", max_entries=8)
def station_forecasts(sid):
    df = B.station_rows(sid)
    return df, B.predict(models(), df)


@st.cache_data(show_spinner="Running the models for every station…", max_entries=16)
def board(t):
    df = B.rows_at(t)
    return df, B.predict(models(), df)


@st.cache_data
def best():
    return B.best_model()


def badge(v, big=False):
    name, col = B.category(v)
    fg = "#191919" if name in ("Moderate", "Satisfactory", "Poor") else "white"
    size = "1.3rem" if big else "0.85rem"
    return (f"<span style='background:{col};color:{fg};padding:3px 10px;border-radius:6px;"
            f"font-weight:600;font-size:{size}'>{name}</span>")


def aqi_bands(ymax):
    lo, rows = 0, []
    for hi, name, col in B.CATEGORIES:
        rows.append({"lo": lo, "hi": min(hi, ymax), "cat": name, "col": col})
        lo = hi
        if hi >= ymax:
            break
    d = pd.DataFrame(rows)
    return alt.Chart(d).mark_rect(opacity=0.10).encode(
        y="lo:Q", y2="hi:Q", color=alt.Color("col:N", scale=None), tooltip=["cat"])


# ---------------------------------------------------------------- sidebar
S = stations()
BEST = best()
st.sidebar.title("🌫️ PM2.5 early warning")
st.sidebar.caption("24-hour-ahead PM2.5 forecasts for CPCB stations, made with the five trained models.")
cities = sorted(S.City.unique())
city = st.sidebar.selectbox("City", cities, index=cities.index("Delhi") if "Delhi" in cities else 0)
cs = S[S.City == city]
label = st.sidebar.selectbox("Station", cs.label.tolist())
st_row = cs[cs.label == label].iloc[0]
sid = st_row.StationId
day = st.sidebar.date_input("Day to forecast", dt.date(2019, 11, 3), min_value=FIRST, max_value=LAST,
                            help="The forecast for each hour of this day is issued 24 hours earlier.")
hour = st.sidebar.slider("Hour (for the board, what-if and explanation)", 0, 23, 9)
chosen = st.sidebar.multiselect("Models to show", B.MODEL_NAMES, default=B.MODEL_NAMES)
st.sidebar.markdown(f"**Best model** (lowest validation RMSE): `{BEST}`")
st.sidebar.caption("Data: Jan 2019 – Jun 2020 (validation and test years, never used for training).")

df_all, pr_all = station_forecasts(sid)
day_ts = pd.Timestamp(day)
mask = (df_all.target_time >= day_ts) & (df_all.target_time < day_ts + pd.Timedelta(days=1))
D, PR = df_all[mask], pr_all[mask]

tabs = st.tabs(["📈 Forecast", "🚨 Early-warning board", "🎛️ What-if", "🔍 Why this forecast?",
                "📊 Model comparison", "ℹ️ About"])

# ---------------------------------------------------------------- 1. forecast
with tabs[0]:
    st.subheader(f"{st_row.StationName}, {city}: {day:%a %d %b %Y}")
    if not st_row.known:
        st.info("This station started reporting after the training period. The models have never seen it, so "
                "they lean on city and all-India patterns. Expect larger errors (the 'new stations' results).")
    if D.empty:
        st.warning("No data for this station on this day (the monitor was offline or had not started yet). "
                   "Try another day.")
    else:
        fmean = PR[f"pred_{BEST}"].mean()
        amean = D.y_pm25_t24.mean()
        pmax = PR[f"proba_{BEST}"].max()
        warn_hours = int((PR[f"proba_{BEST}"] > 0.5).sum())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"Forecast daily mean ({BEST})", f"{fmean:.0f} µg/m³")
        c1.markdown(badge(fmean, big=True), unsafe_allow_html=True)
        c2.metric("Actual daily mean", f"{amean:.0f} µg/m³", f"{fmean - amean:+.0f} forecast error", delta_color="off")
        c2.markdown(badge(amean, big=True), unsafe_allow_html=True)
        c3.metric("Highest P(Poor or worse)", f"{pmax:.0%}")
        c4.metric("Hours flagged Poor or worse", f"{warn_hours} / {len(D)}",
                  f"actual: {int((D.y_pm25_t24 > B.POOR).sum())}", delta_color="off")
        if fmean > B.POOR or warn_hours >= 6:
            st.error(f"**Early warning:** PM2.5 is expected to reach *Poor or worse* (> {B.POOR:.0f} µg/m³) "
                     f"at this station for {warn_hours} hours of the day.")
        else:
            st.success("No early warning: PM2.5 is expected to stay at or below *Moderate* for most of the day.")

        long = [pd.DataFrame({"time": D.target_time, "PM2.5": D.y_pm25_t24, "series": "actual"})]
        for m in chosen + ["persistence"]:
            long.append(pd.DataFrame({"time": D.target_time, "PM2.5": PR[f"pred_{m}"], "series": m}))
        L = pd.concat(long)
        order = ["actual"] + chosen + ["persistence"]
        ymax = float(np.nanmax(L["PM2.5"])) * 1.1
        lines = alt.Chart(L).mark_line(point=alt.OverlayMarkDef(size=30)).encode(
            x=alt.X("time:T", title="hour of the forecast day", axis=alt.Axis(format="%H:%M")),
            y=alt.Y("PM2.5:Q", title="PM2.5, µg/m³"),
            color=alt.Color("series:N", scale=alt.Scale(domain=order, range=[COLOR[s] for s in order]), title=None),
            strokeWidth=alt.condition(alt.datum.series == "actual", alt.value(3), alt.value(2)),
            strokeDash=alt.condition(alt.datum.series == "persistence", alt.value([5, 4]), alt.value([1, 0])),
            tooltip=["series", alt.Tooltip("time:T", format="%d %b %H:%M"), alt.Tooltip("PM2.5:Q", format=".0f")])
        st.altair_chart((aqi_bands(ymax) + lines).properties(height=360), width="stretch")
        st.caption("Shaded bands are the CPCB AQI categories. Each point is a forecast issued 24 h before that hour. "
                   "Persistence (dashed) assumes that tomorrow repeats today.")

        rows = []
        for m in chosen + ["persistence", "seasonal"]:
            p = PR[f"pred_{m}"]
            rows.append({"model": m, "forecast daily mean": p.mean(), "category": B.category(p.mean())[0],
                         "MAE today": np.abs(p - D.y_pm25_t24).mean(),
                         "hours forecast > 90": int((p > B.POOR).sum()),
                         "P(Poor+) max": PR[f"proba_{m}"].max() if m in B.MODEL_NAMES else np.nan})
        st.dataframe(pd.DataFrame(rows).set_index("model").style.format(
            {"forecast daily mean": "{:.0f}", "MAE today": "{:.1f}", "P(Poor+) max": "{:.0%}"}, na_rep="–"))

    with st.expander("📅 The surrounding month: daily means, forecast vs actual"):
        mm = (df_all.target_time >= day_ts - pd.Timedelta(days=15)) & (df_all.target_time < day_ts + pd.Timedelta(days=16))
        if mm.any():
            g = pd.DataFrame({"date": df_all.target_time[mm].dt.floor("D"), "actual": df_all.y_pm25_t24[mm],
                              **{m: pr_all[f"pred_{m}"][mm] for m in [BEST, "persistence"]}}).groupby("date").mean().reset_index()
            G = g.melt("date", var_name="series", value_name="PM2.5")
            o = ["actual", BEST, "persistence"]
            ch = alt.Chart(G).mark_line(point=True).encode(
                x=alt.X("date:T", title=None), y=alt.Y("PM2.5:Q", title="daily mean PM2.5"),
                color=alt.Color("series:N", scale=alt.Scale(domain=o, range=[COLOR[s] for s in o]), title=None),
                tooltip=["series", "date:T", alt.Tooltip("PM2.5:Q", format=".0f")])
            rule = alt.Chart(pd.DataFrame({"d": [day_ts]})).mark_rule(color="#666666", strokeDash=[3, 3]).encode(x="d:T")
            st.altair_chart((aqi_bands(float(G["PM2.5"].max()) * 1.1) + ch + rule).properties(height=280), width="stretch")

    with st.expander("🏁 This station's track record (Jan 2019 – Jun 2020)"):
        y = df_all.y_pm25_t24
        rec = pd.DataFrame({m: {"RMSE": np.sqrt(((pr_all[f"pred_{m}"] - y) ** 2).mean()),
                                "MAE": (pr_all[f"pred_{m}"] - y).abs().mean(),
                                "bias": (pr_all[f"pred_{m}"] - y).mean()}
                            for m in B.MODEL_NAMES + ["persistence", "seasonal"]}).T
        rec["RMSE vs persistence"] = 1 - rec.RMSE / rec.loc["persistence", "RMSE"]
        st.dataframe(rec.style.format({"RMSE": "{:.1f}", "MAE": "{:.1f}", "bias": "{:+.1f}", "RMSE vs persistence": "{:+.0%}"}))
        st.caption(f"Computed live over {len(df_all):,} hourly forecasts for this station.")

# ---------------------------------------------------------------- 2. board
with tabs[1]:
    t_target = day_ts + pd.Timedelta(hours=hour)
    st.subheader(f"All stations: forecast for {t_target:%a %d %b %Y, %H:%M} (issued 24 h earlier)")
    bd, bp = board(t_target - pd.Timedelta(hours=24))
    if bd.empty:
        st.warning("No station has data for this hour.")
    else:
        B_ = bd[["StationId", "City", "y_pm25_t24", "known_station"]].merge(S[["StationId", "StationName", "lat", "lon"]], on="StationId")
        B_["forecast"] = bp[f"pred_{BEST}"].to_numpy()
        B_["P(Poor+)"] = bp[f"proba_{BEST}"].to_numpy()
        B_["category"] = B_.forecast.map(lambda v: B.category(v)[0])
        B_["warn"] = (B_.forecast > B.POOR) | (B_["P(Poor+)"] > 0.5)
        hexc = B_.forecast.map(lambda v: B.category(v)[1])
        B_["rgb"] = hexc.map(lambda h: [int(h[i:i + 2], 16) for i in (1, 3, 5)] + [220])
        B_["fc_txt"] = B_.forecast.round(0).astype(int).astype(str)
        B_["act_txt"] = B_.y_pm25_t24.round(0).astype("Int64").astype(str)
        a, b_, c = st.columns(3)
        a.metric("Stations reporting", len(B_))
        b_.metric("Stations warned (Poor or worse)", int(B_.warn.sum()))
        actual_poor = B_.y_pm25_t24 > B.POOR
        hits = int((B_.warn & actual_poor).sum())
        c.metric("Warnings that came true", f"{hits} / {int(B_.warn.sum())}", f"missed: {int((~B_.warn & actual_poor).sum())}", delta_color="off")
        layer = pdk.Layer("ScatterplotLayer", data=B_, get_position=["lon", "lat"], get_fill_color="rgb",
                          get_radius=18000, radius_min_pixels=5, radius_max_pixels=18, pickable=True,
                          stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=1)
        view = pdk.ViewState(latitude=22.5, longitude=80, zoom=3.8)
        st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view, map_style=None,
                                 tooltip={"text": "{StationName}\nforecast {fc_txt} µg/m³ ({category})\nactual {act_txt}"}))
        st.caption("Colour = forecast AQI category (CPCB colours). Hover a dot for details.")
        show = B_.sort_values("forecast", ascending=False)[["City", "StationName", "forecast", "category", "P(Poor+)", "y_pm25_t24", "warn"]]
        st.dataframe(show.rename(columns={"y_pm25_t24": "actual", "warn": "warning issued"}).style.format(
            {"forecast": "{:.0f}", "P(Poor+)": "{:.0%}", "actual": "{:.0f}"}), hide_index=True)

# ---------------------------------------------------------------- 3. what-if
with tabs[2]:
    st.subheader("What if the weather or fire activity were different?")
    if D.empty:
        st.warning("No data for this station-day.")
    else:
        hrs = D.target_time.dt.hour.tolist()
        h = hour if hour in hrs else hrs[0]
        row = D[D.target_time.dt.hour == h].iloc[[0]]
        st.caption(f"Forecast for {row.target_time.iloc[0]:%d %b %Y %H:%M}, issued at {row.Datetime.iloc[0]:%d %b %H:%M}. "
                   "The sliders change the weather and fire inputs *at issue time* and re-run every model.")
        c1, c2 = st.columns([1, 2])
        with c1:
            blh = st.slider("Boundary-layer height ×", 0.25, 3.0, 1.0, 0.05,
                            help=f"Now: {row.w_blh.iloc[0]:.0f} m. A deeper mixing layer dilutes pollution.")
            wind = st.slider("Wind speed ×", 0.25, 3.0, 1.0, 0.05, help=f"Now: {row.w_wspd.iloc[0]:.1f} km/h.")
            rain = st.slider("Rain in the past 24 h (mm)", 0.0, 50.0, float(np.nan_to_num(row.w_rain_sum24.iloc[0])), 0.5)
            temp = st.slider("Temperature change (°C)", -10.0, 10.0, 0.0, 0.5, help=f"Now: {row.w_temp.iloc[0]:.1f} °C.")
            fires = st.slider("Fire activity ×", 0.0, 5.0, 1.0, 0.1,
                              help=f"Now: {row.fire_n300_24h.iloc[0]:.0f} fires within 300 km in the last 24 h "
                                   f"({row.fire_upwind300_24h.iloc[0]:.1f} upwind-weighted).")
            past = st.checkbox("Also change the past-24 h averages of BLH and wind", value=False,
                               help="Off by default. Explainability (Analysis F) found that the boosters learned an "
                                    "unphysical sign for these redundant features, so with this on, calmer air can "
                                    "*lower* the forecast. Try it to see a model artifact in action.")
        sc = B.scenario(row, blh=blh, wind=wind, rain=rain, temp=temp, fires=fires, include_past=past)
        M = models()
        base, new = B.predict(M, row), B.predict(M, sc)
        W = pd.DataFrame({"model": B.MODEL_NAMES,
                          "current inputs": [base[f"pred_{m}"].iloc[0] for m in B.MODEL_NAMES],
                          "scenario": [new[f"pred_{m}"].iloc[0] for m in B.MODEL_NAMES]})
        W["change"] = W.scenario - W["current inputs"]
        with c2:
            Lw = W.melt("model", ["current inputs", "scenario"], var_name="inputs", value_name="forecast")
            ch = alt.Chart(Lw).mark_bar(cornerRadiusEnd=4).encode(
                y=alt.Y("model:N", title=None, sort=B.MODEL_NAMES), yOffset="inputs:N",
                x=alt.X("forecast:Q", title="PM2.5 forecast, µg/m³"),
                color=alt.Color("inputs:N", scale=alt.Scale(domain=["current inputs", "scenario"], range=["#a6c9f2", "#257de0"]), title=None),
                tooltip=["model", "inputs", alt.Tooltip("forecast:Q", format=".0f")])
            rule = alt.Chart(pd.DataFrame({"x": [B.POOR]})).mark_rule(color="#FF9900", strokeDash=[4, 3]).encode(x="x:Q")
            st.altair_chart((ch + rule).properties(height=300), width="stretch")
            st.dataframe(W.set_index("model").style.format("{:.1f}"))
        st.caption("Tree models cannot extrapolate: beyond the range seen in training, the forecast stops changing. "
                   "Only the weather at issue time changes here, so this shows how the model *responds*, not a full physical simulation.")

# ---------------------------------------------------------------- 4. explanation
with tabs[3]:
    st.subheader("Why did the model forecast this value?")
    if D.empty:
        st.warning("No data for this station-day.")
    else:
        hrs = D.target_time.dt.hour.tolist()
        h = hour if hour in hrs else hrs[0]
        row = D[D.target_time.dt.hour == h].iloc[[0]]
        mname = st.selectbox("Model to explain", B.SHAP_OK, index=B.SHAP_OK.index(BEST) if BEST in B.SHAP_OK else 0,
                             help="AdaBoost has no exact TreeSHAP; see notebook 07 for its permutation importance.")
        M = models()
        contrib, base_v = B.explain(M, row, mname, None if mname == "XGBoost" else explainer(mname))
        pred = float(M["reg"][mname].predict(B.matrix(M, row, mname))[0])
        k1, k2, k3 = st.columns(3)
        k1.metric("Average forecast (starting point)", f"{base_v:.0f}")
        k2.metric(f"{mname} forecast", f"{pred:.0f}", f"{pred - base_v:+.0f} from the features", delta_color="off")
        k3.metric("Actual", f"{row.y_pm25_t24.iloc[0]:.0f}")
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)
        n = st.slider("Features to show", 5, 25, 12)
        shown = top.head(n)
        E = pd.DataFrame({"feature": [f"{f} = {row[f].iloc[0]:.3g}" for f in shown.index] + ["all other features"],
                          "contribution": list(shown.values) + [top.iloc[n:].sum()]})
        E["direction"] = np.where(E.contribution > 0, "raises forecast", "lowers forecast")
        ch = alt.Chart(E).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("feature:N", sort=None, title=None), x=alt.X("contribution:Q", title="contribution, µg/m³"),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["raises forecast", "lowers forecast"], range=["#ec4647", "#257de0"]), title=None),
            tooltip=["feature", alt.Tooltip("contribution:Q", format="+.1f")])
        st.altair_chart(ch.properties(height=max(260, 24 * len(E))), width="stretch")
        grp = contrib.groupby(lambda f: B.feature_group(f)).sum().sort_values()
        st.markdown("**By feature group**")
        st.dataframe(grp.rename("contribution, µg/m³").to_frame().style.format("{:+.1f}"))
        st.caption("SHAP values: starting point + all contributions = this forecast exactly (TreeSHAP).")

# ---------------------------------------------------------------- 5. comparison
with tabs[4]:
    st.subheader("How the models compare (from the benchmark run)")
    reg = pd.read_csv(B.TAB / "benchmark_regression.csv")
    cls = pd.read_csv(B.TAB / "benchmark_classification.csv")
    es = st.radio("Evaluation set", ["test_known", "test_new", "val"], horizontal=True,
                  format_func={"test_known": "Test year, known stations", "test_new": "Test year, new stations",
                               "val": "Validation (H1 2019)"}.get)
    r = reg[reg.eval_set == es].copy()
    r["model "] = r.model.str.replace("Baseline: ", "") + np.where(r.variant.str.startswith("PCA"), " (PCA)", "")
    r["bar_color"] = np.select([r.variant == "all features", r.variant == "-"], ["#257de0", "#9a9a9a"], "#a6c9f2")
    ch = alt.Chart(r).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("model :N", sort="x", title=None), x=alt.X("RMSE:Q", title="RMSE, µg/m³ (lower is better)"),
        color=alt.Color("bar_color:N", scale=None),
        tooltip=["model ", "variant", alt.Tooltip("RMSE:Q", format=".2f"), alt.Tooltip("MAE:Q", format=".2f"), alt.Tooltip("R2:Q", format=".3f")])
    st.altair_chart(ch.properties(height=380), width="stretch")
    st.caption("Dark blue = all features; light blue = PCA; grey = baselines.")
    st.markdown("**Regression metrics**")
    st.dataframe(r.drop(columns=["model ", "bar_color"]).set_index(["model", "variant"]).drop(columns="eval_set").style.format(precision=2))
    st.markdown("**'Poor or worse' alerts: derived from the regression vs direct classifier**")
    st.dataframe(cls[cls.eval_set == es].set_index(["model", "variant"]).drop(columns="eval_set").style.format(precision=3))
    for folder, title in [("modelling", "Benchmark figures"), ("error_analysis", "Error analysis (E)"),
                          ("ablation", "Ablation and feature selection (A)"), ("explainability", "Explainability (F)")]:
        files = sorted((B.FIGS / folder).glob("*.png"))
        if files:
            with st.expander(f"🖼️ {title}"):
                for f in files:
                    st.image(str(f), caption=f.stem.replace("_", " "))

# ---------------------------------------------------------------- 6. about
with tabs[5]:
    st.subheader("About this forecast")
    st.markdown(f"""
**Task.** Forecast hourly PM2.5 at a station **24 hours ahead**, and warn when it will be **Poor or worse (> 90 µg/m³)**.

**Data.**
- CPCB continuous monitors, 2015–2020: 110 stations in 26 cities.
- ERA5 weather reanalysis, from Open-Meteo.
- NASA FIRMS fire hotspots.
- Indian holiday and festival calendars.

**Features.** 110 features, all available when the forecast is issued:
- pollutant readings and their lags;
- rolling statistics;
- city neighbours;
- weather at issue time (never the future weather);
- fires counted with a 3-hour reporting delay;
- calendar;
- the station's typical level.

**Models.**
- Decision Tree, Random Forest, AdaBoost, HistGradientBoosting and XGBoost, each tuned on validation (Jan–Jun 2019).
- Persistence and seasonal baselines.
- Every forecast in this app is computed **live** by the saved models on stored feature rows.

**Training period.** 2015–2018, using a stratified sample of 2.5 lakh rows. This app shows **Jan 2019 – Jun 2020**, which no model was trained on.

**Best model** (validation RMSE): **{BEST}**.

**Limitations.**
- Forecasts damp sudden spikes such as Diwali night: they rise, but far less than the actual peak.
- New stations are less accurate.
- The weather is what was observed at issue time; an operational system would add numerical weather forecasts. The ablation estimates that upper bound.
""")
