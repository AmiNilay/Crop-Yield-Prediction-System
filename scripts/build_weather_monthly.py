"""Download monthly NASA POWER weather for every state (about 30 seconds).

Writes data/weather_monthly.json. Run it only to add newer years or states.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import requests

from src.components.season_weather import MONTHLY_PATH
from src.utils.geo_coords import get_coordinates

URL = "https://power.larc.nasa.gov/api/temporal/monthly/point"
PARAMETERS = ["T2M", "PRECTOTCORR", "RH2M", "ALLSKY_SFC_SW_DWN"]
FIRST_YEAR = 1997


def fetch(state: str) -> list:
    lat, lon = get_coordinates(state)
    last_year = date.today().year - 1
    response = requests.get(
        URL,
        params={
            "parameters": ",".join(PARAMETERS), "community": "AG",
            "latitude": lat, "longitude": lon,
            "start": FIRST_YEAR, "end": last_year, "format": "JSON",
        },
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()["properties"]["parameter"]
    rows = [
        [data[p][f"{year}{month:02d}"] for p in PARAMETERS]
        for year in range(FIRST_YEAR, last_year + 1)
        for month in range(1, 13)
    ]
    if any(value < -990 for row in rows for value in row):
        raise ValueError(f"NASA POWER has gaps for {state}")
    return rows


def main() -> None:
    schema = json.loads((ROOT / "models" / "feature_schema.json").read_text("utf-8"))
    states = schema["unique_state"]
    with ThreadPoolExecutor(4) as pool:
        rows = dict(zip(states, pool.map(fetch, states)))
    body = ",\n".join(
        f"{json.dumps(s)}:{json.dumps(r, separators=(',', ':'))}" for s, r in rows.items()
    )
    MONTHLY_PATH.write_text(
        '{"source":"NASA POWER monthly, community AG",\n'
        '"columns":["temperature C","rain mm/day","humidity %","sunlight MJ/m2/day"],\n'
        f'"first_year":{FIRST_YEAR},\n"states":{{\n{body}\n}}}}\n',
        encoding="utf-8",
    )
    print(f"{MONTHLY_PATH}: {len(rows)} states, {MONTHLY_PATH.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
