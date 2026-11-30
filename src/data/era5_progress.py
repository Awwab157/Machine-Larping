"""Show progress of the background ERA5 download.

Usage (from the project folder):
    .venv\\Scripts\\python.exe src\\data\\era5_progress.py           # one snapshot
    .venv\\Scripts\\python.exe src\\data\\era5_progress.py --watch   # refresh every 15 s (Ctrl+C to stop)
"""
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ERA5 = ROOT / "data" / "raw" / "era5"
LOG = ROOT / "data" / "raw" / "era5_download.log"
YEARS_PER_CELL = 7  # 2014 (Dec margin) to 2020


def snapshot() -> str:
    cells = pd.read_csv(ERA5 / "station_cells.csv").cell_id.nunique()
    total = cells * YEARS_PER_CELL
    files = sorted(ERA5.glob("*/*.parquet"), key=lambda p: p.stat().st_mtime)
    done = len(files)
    pct = done / total
    bar = "#" * int(pct * 40) + "-" * (40 - int(pct * 40))

    eta = "estimating..."
    recent = [f.stat().st_mtime for f in files[-30:]]
    if len(recent) >= 2 and done < total:
        gaps = [b - a for a, b in zip(recent, recent[1:])]
        rate = sorted(gaps)[len(gaps) // 2]  # median seconds per file (ignores pauses such as quota waits)
        finish = datetime.now() + timedelta(seconds=rate * (total - done))
        eta = f"~{rate * (total - done) / 60:.0f} min left (around {finish:%H:%M}), {rate:.0f} s per file"
    elif done >= total:
        eta = "complete"

    last = LOG.read_bytes().replace(b"\x00", b"").decode("utf-8", errors="ignore") if LOG.exists() else ""
    lines = [l for l in last.splitlines() if l.strip()]
    tail = lines[-1] if lines else "(no log yet)"
    idle = (time.time() - files[-1].stat().st_mtime) / 60 if files else 0
    if "daily limit reached" in tail:
        eta = eta.split(" (around")[0].replace("~", "then ~") + " of downloading after the quota resets"
        warn ="\n  STATUS: waiting for Open-Meteo's daily quota to reset (resumes automatically at the time shown above)."
    elif idle > 15 and done < total:
        warn = f"\n  WARNING: no new file for {idle:.0f} min - check the log for rate-limit messages."
    else:
        warn = ""
    return (f"ERA5 download  [{bar}] {done}/{total} files ({pct:.0%})\n"
            f"  {eta}\n  last log line: {tail}{warn}")


if __name__ == "__main__":
    if "--watch" in sys.argv:
        try:
            while True:
                print("\033[2J\033[H" + datetime.now().strftime("%H:%M:%S  ") + snapshot(), flush=True)
                time.sleep(15)
        except KeyboardInterrupt:
            pass
    else:
        print(snapshot())
