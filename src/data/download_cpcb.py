"""Download the CPCB 'Air Quality Data in India (2015-2020)' dataset from Kaggle.

Source: https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india
(compiled from the Central Pollution Control Board CAAQMS portal).
Requires a Kaggle API token in ~/.kaggle/access_token (or KAGGLE_API_TOKEN).
"""
import subprocess
import sys
from pathlib import Path

DATASET = "rohanrao/air-quality-data-in-india"
OUT = Path(__file__).resolve().parents[2] / "data" / "raw" / "cpcb"
EXPECTED = ["city_day.csv", "city_hour.csv", "station_day.csv", "station_hour.csv", "stations.csv"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if all((OUT / f).exists() for f in EXPECTED):
        print("CPCB files already present, skipping download.")
        return
    kaggle = Path(sys.executable).with_name("kaggle.exe" if sys.platform == "win32" else "kaggle")
    subprocess.run([str(kaggle), "datasets", "download", "-d", DATASET, "-p", str(OUT), "--unzip"], check=True)
    missing = [f for f in EXPECTED if not (OUT / f).exists()]
    if missing:
        raise SystemExit(f"Download finished but files are missing: {missing}")
    print("Downloaded:", ", ".join(EXPECTED))


if __name__ == "__main__":
    main()
