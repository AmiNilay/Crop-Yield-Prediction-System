"""Growing-season weather: the weather features the yield model is trained on.

Training, past-year predictions and forecasts all build their features here,
so the model always sees the same quantities.

Source: monthly NASA POWER values per state, bundled in
data/weather_monthly.json (rebuild with scripts/build_weather_monthly.py).
"""

import calendar
import json
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, NamedTuple, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
MONTHLY_PATH: Path = PROJECT_ROOT / "data" / "weather_monthly.json"

WEATHER_FEATURES: List[str] = [
    "mean_temperature",        # °C
    "total_precipitation",     # mm over the season
    "mean_relative_humidity",  # %
    "mean_solar_radiation",    # MJ/m²/day
]
RAIN: int = WEATHER_FEATURES.index("total_precipitation")

# "Normal" weather is the average of these crop years.
NORMAL_YEARS = range(2005, 2025)

# Season -> (first month, number of months, years after the crop year).
# A crop year runs from about June to May. AUTUMN and WINTER are mostly rice
# and are named for the harvest, so their growing months come earlier.
_SEASONS: Dict[str, Tuple[int, int, int]] = {
    "KHARIF": (6, 5, 0),       # Jun-Oct
    "RABI": (11, 5, 0),        # Nov-Mar
    "SUMMER": (2, 4, 1),       # Feb-May of the next calendar year
    "AUTUMN": (5, 5, 0),       # May-Sep
    "WINTER": (7, 6, 0),       # Jul-Dec
    "WHOLE YEAR": (6, 12, 0),  # Jun-May
}
SEASONS: List[str] = list(_SEASONS)


class WeatherUnavailableError(RuntimeError):
    """Raised when there is no usable weather for a request."""


class Month(NamedTuple):
    year: int
    month: int

    @property
    def days(self) -> int:
        return calendar.monthrange(self.year, self.month)[1]


def season_months(season: str, crop_year: int) -> List[Month]:
    """Calendar months in which a season's crop grows."""
    try:
        first, count, offset = _SEASONS[season.strip().upper()]
    except KeyError:
        raise WeatherUnavailableError(f"Unknown season '{season}'.") from None
    start = (crop_year + offset) * 12 + first - 1
    return [Month(i // 12, i % 12 + 1) for i in range(start, start + count)]


def season_label(months: List[Month]) -> str:
    """For example 'Nov 2014 to Mar 2015'."""
    first, last = months[0], months[-1]
    return (
        f"{calendar.month_abbr[first.month]} {first.year} to "
        f"{calendar.month_abbr[last.month]} {last.year}"
    )


@lru_cache(maxsize=1)
def _monthly() -> Tuple[int, Dict[str, np.ndarray]]:
    """First year, and per state an array [month index, feature] of daily rates."""
    raw = json.loads(MONTHLY_PATH.read_text(encoding="utf-8"))
    return raw["first_year"], {
        state.casefold(): np.array(rows, dtype=float)
        for state, rows in raw["states"].items()
    }


def month_values(state: str, month: Month) -> np.ndarray:
    """Recorded values for one month. Rain is in mm per day."""
    first_year, states = _monthly()
    rows = states.get(state.strip().casefold())
    if rows is None:
        raise WeatherUnavailableError(f"No weather records for '{state}'.")
    index = (month.year - first_year) * 12 + month.month - 1
    if not 0 <= index < len(rows):
        raise WeatherUnavailableError(
            f"No weather records for {state} in {month.year}-{month.month:02d}."
        )
    return rows[index]


def month_normal(state: str, month: int) -> np.ndarray:
    """Average recorded values for a calendar month. Rain is in mm per day."""
    return np.mean([month_values(state, Month(y, month)) for y in NORMAL_YEARS], axis=0)


def combine(parts: List[Tuple[float, np.ndarray]]) -> Dict[str, float]:
    """Combine (days, daily values) parts into season features."""
    days = np.array([d for d, _ in parts], dtype=float)
    values = np.average(np.array([v for _, v in parts]), axis=0, weights=days)
    values[RAIN] *= days.sum()
    return dict(zip(WEATHER_FEATURES, map(float, values)))


def get_season_weather(state: str, season: str, crop_year: int) -> Dict[str, float]:
    """Recorded weather for the season a crop grew in."""
    return combine(
        [(m.days, month_values(state, m)) for m in season_months(season, crop_year)]
    )


@lru_cache(maxsize=1024)
def _season_history(state: str, season: str) -> np.ndarray:
    first_year, states = _monthly()
    rows = states.get(state.strip().casefold())
    last_year = first_year + (len(rows) // 12 if rows is not None else 0)
    history = []
    for year in range(first_year, last_year):
        try:
            history.append(list(get_season_weather(state, season, year).values()))
        except WeatherUnavailableError:
            continue
    if not history:
        raise WeatherUnavailableError(f"No weather records for '{state}'.")
    return np.array(history)


def season_range(state: str, season: str) -> Tuple[np.ndarray, np.ndarray]:
    """Lowest and highest recorded season values, in WEATHER_FEATURES order."""
    history = _season_history(state, season)
    return history.min(axis=0), history.max(axis=0)


def season_variation(state: str, season: str) -> Dict[str, float]:
    """Year-to-year standard deviation of each season feature."""
    return dict(
        zip(WEATHER_FEATURES, map(float, _season_history(state, season).std(axis=0)))
    )


def get_season_normal(state: str, season: str) -> Dict[str, float]:
    """Average weather for a season, from NORMAL_YEARS."""
    months = season_months(season, 2001)  # any non-leap span: only months matter
    return combine([(m.days, month_normal(state, m.month)) for m in months])


def current_or_next_season(season: str, today: date) -> List[Month]:
    """Months of the first run of a season that has not finished yet."""
    for year in range(today.year - 2, today.year + 2):
        months = season_months(season, year)
        if date(*months[-1], months[-1].days) >= today:
            return months
    raise AssertionError("unreachable: a season recurs every year")


def add_season_weather(df: pd.DataFrame) -> pd.DataFrame:
    """Add season weather columns, looked up by state, season and crop_year.

    Rows without records get NaN. Row order is preserved.
    """
    keys = ["state", "season", "crop_year"]
    rows = []
    for state, season, year in df[keys].drop_duplicates().itertuples(index=False):
        try:
            weather = get_season_weather(str(state), str(season), int(year))
        except WeatherUnavailableError:
            weather = dict.fromkeys(WEATHER_FEATURES, np.nan)
        rows.append({"state": state, "season": season, "crop_year": year, **weather})
    df = df.drop(columns=[c for c in WEATHER_FEATURES if c in df.columns])
    return df.merge(pd.DataFrame(rows), on=keys, how="left")
