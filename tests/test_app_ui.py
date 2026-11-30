"""Headless UI test: runs app/app.py with Streamlit's AppTest and checks that every tab renders without
exceptions for a few station/day/hour choices, including a new station and a day without data. Run:
    .venv\\Scripts\\python.exe tests\\test_app_ui.py
"""
import datetime as dt
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "app.py")
results = []


def run(label, setup=None):
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    if setup:
        setup(at)
        at.run()
    errs = [e.value for e in at.exception]
    n_metrics, n_frames, n_charts = len(at.metric), len(at.dataframe), len(at.get("arrow_vega_lite_chart"))
    results.append((label, "PASS" if not errs else "FAIL",
                    f"{n_metrics} metrics, {n_frames} tables, {n_charts} charts" if not errs else str(errs)[:300]))
    return at


at = run("default (Delhi, 3 Nov 2019)")
cities = at.sidebar.selectbox[0].options


def pick(city, station_idx=0, day=None, hour=None, extra=None):
    def f(a):
        a.sidebar.selectbox[0].select(city).run()
        a.sidebar.selectbox[1].set_value(a.sidebar.selectbox[1].options[station_idx])
        if day:
            a.sidebar.date_input[0].set_value(day)
        if hour is not None:
            a.sidebar.slider[0].set_value(hour)
        if extra:
            extra(a)
    return f


run("Bengaluru, monsoon day", pick("Bengaluru", 0, dt.date(2019, 8, 10), 15))
mumbai_new = None
probe = AppTest.from_file(APP, default_timeout=300)
probe.run()
probe.sidebar.selectbox[0].select("Mumbai").run()
opts = probe.sidebar.selectbox[1].options
idx_new = next((i for i, o in enumerate(opts) if "new station" in o), 0)
run(f"Mumbai new station ({opts[idx_new][:30]}…)", pick("Mumbai", idx_new, dt.date(2020, 1, 15), 8))
run("COVID lockdown, Delhi", pick("Delhi", 3, dt.date(2020, 4, 10), 20))
run("what-if with past averages on", pick("Delhi", 0, dt.date(2019, 11, 3), 9,
                                          extra=lambda a: [c.check() for c in a.checkbox]))
run("day with no data (early 2019, new station)", pick("Mumbai", idx_new, dt.date(2019, 1, 5), 0))

w = max(len(n) for n, _, _ in results)
for name, status, detail in results:
    print(f"{status}  {name:<{w}}  {detail}")
print(f"\n{sum(s == 'PASS' for _, s, _ in results)}/{len(results)} scenarios passed")
raise SystemExit(0 if all(s == "PASS" for _, s, _ in results) else 1)
