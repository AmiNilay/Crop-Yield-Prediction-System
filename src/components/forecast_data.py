"""Season weather forecasts on the same scale as the model's training data.

Open-Meteo's raw seasonal values are not bias-corrected, so they cannot be
mixed with NASA POWER records. This module uses Open-Meteo's monthly
*anomalies* (forecast minus that model's own normal) and adds them to the NASA
normals. A season is assembled from up to three parts:

  1. days already past:           NASA POWER observations
  2. days inside the forecast:    NASA normal + Open-Meteo anomaly
  3. days beyond the forecast:    NASA normal

Source: Open-Meteo Seasonal Forecast API (ECMWF SEAS5 ensemble mean).
Licence: CC BY 4.0, attribution "Weather data by Open-Meteo.com".
"""

import copy
import json
import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

from src.components import weather_data
from src.components.season_weather import (
    RAIN,
    WEATHER_FEATURES,
    Month,
    WeatherUnavailableError,
    combine,
    current_or_next_season,
    get_season_normal,
    month_normal,
    season_label,
    season_range,
    season_variation,
)
from src.utils.geo_coords import get_coordinates

logger = logging.getLogger(__name__)

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
CACHE_DIR: Path = PROJECT_ROOT / "data" / "processed"
CACHE_PATH: Path = CACHE_DIR / "season_forecast_cache.json"
CACHE_TTL: timedelta = timedelta(days=3)

FORECAST_API_URL: str = "https://seasonal-api.open-meteo.com/v1/seasonal"
FORECAST_DAYS: int = 210  # the API's maximum, seven months
REQUEST_TIMEOUT: int = 60
FORECAST_FEATURES: List[str] = WEATHER_FEATURES

_VARIABLES: List[str] = [
    "temperature_2m_anomaly",       # K
    "precipitation_anomaly",        # mm per month
    "dew_point_2m_anomaly",         # K
    "shortwave_radiation_anomaly",  # MJ/m² per month
]

_cache: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
#  Cache
# ---------------------------------------------------------------------------

def _get_cache() -> Dict[str, Any]:
    global _cache
    if _cache is None:
        try:
            _cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except FileNotFoundError:
            _cache = {}
        except Exception as exc:
            logger.warning("Ignoring unreadable forecast cache: %s", exc)
            _cache = {}
    return _cache


def _save_cache(cache: Dict[str, Any]) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
    except Exception as exc:
        logger.error("Could not save forecast cache: %s", exc)


def clear_cache() -> None:
    """Forget cached forecasts, in memory and on disk."""
    global _cache
    _cache = None
    CACHE_PATH.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
#  Building a season
# ---------------------------------------------------------------------------

def _dew_point(temperature: float, humidity: float) -> float:
    a = np.log(humidity / 100) + 17.625 * temperature / (243.04 + temperature)
    return 243.04 * a / (17.625 - a)


def _humidity(temperature: float, dew_point: float) -> float:
    def vapour(t: float) -> float:
        return np.exp(17.625 * t / (243.04 + t))

    return float(np.clip(100 * vapour(dew_point) / vapour(temperature), 1, 100))


def apply_anomaly(normal: np.ndarray, anomaly: Dict[str, float], days: int) -> np.ndarray:
    """Add one month's anomalies to that month's normal daily values."""
    temperature, rain, humidity, sunlight = normal
    new_temperature = temperature + anomaly["temperature_2m_anomaly"]
    dew_point = _dew_point(temperature, humidity) + anomaly["dew_point_2m_anomaly"]
    return np.array([
        new_temperature,
        max(0.0, rain + anomaly["precipitation_anomaly"] / days),
        _humidity(new_temperature, dew_point),
        max(0.0, sunlight + anomaly["shortwave_radiation_anomaly"] / days),
    ])


def _fetch_anomalies(lat: float, lon: float) -> Dict[Month, Dict[str, float]]:
    response = requests.get(
        FORECAST_API_URL,
        params={
            "latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}",
            "monthly": ",".join(_VARIABLES),
            "forecast_days": FORECAST_DAYS, "timezone": "Asia/Kolkata",
        },
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    monthly = response.json()["monthly"]
    result = {}
    for i, stamp in enumerate(monthly["time"]):
        values = {v: monthly[v][i] for v in _VARIABLES}
        if all(v is not None for v in values.values()):
            result[Month(int(stamp[:4]), int(stamp[5:7]))] = values
    return result


def _observed(state: str, start: date, end: date) -> Optional[np.ndarray]:
    """Average daily values between two dates, or None if unavailable."""
    lat, lon = get_coordinates(state)
    try:
        raw = weather_data._fetch_nasa_power(
            lat, lon, start.strftime("%Y%m%d"), end.strftime("%Y%m%d")
        )
    except Exception as exc:
        logger.warning("No recent observations for %s: %s", state, exc)
        return None
    values = np.array([raw[f] for f in WEATHER_FEATURES], dtype=float)
    values[RAIN] /= weather_data._DAILY_TO_MM_YEAR
    return values if np.isfinite(values).all() else None


def _confidence(near_share: float) -> str:
    """Rate a forecast by the share observed or due within 30 days.

    Seasonal forecasts lose most of their skill after the first weeks.
    """
    if near_share >= 0.7:
        return "high"
    return "medium" if near_share >= 0.3 else "low"


def build_season_forecast(
    state: str,
    season: str,
    anomalies: Dict[Month, Dict[str, float]],
    today: date,
) -> Dict[str, Any]:
    """Assemble the current or next run of a season."""
    months = current_or_next_season(season, today)
    label = season_label(months)
    start, end = date(*months[0], 1), date(*months[-1], months[-1].days)
    total = (end - start).days + 1

    parts: List[Tuple[float, np.ndarray]] = []
    past_days = max(0, (today - start).days)
    observed = (
        _observed(state, start, today - timedelta(days=1)) if past_days else None
    )
    if observed is not None:
        parts.append((past_days, observed))

    forecast_days = near_days = 0
    for month in months:
        first = date(*month, 1)
        last = date(*month, month.days)
        normal = month_normal(state, month.month)
        done = min(max((today - first).days, 0), month.days)
        if done and observed is None:
            parts.append((done, normal))
        remaining = month.days - done
        if not remaining:
            continue
        if month in anomalies:
            parts.append((remaining, apply_anomaly(normal, anomalies[month], month.days)))
            forecast_days += remaining
            near_end = min(last, today + timedelta(days=29))
            near_days += max(0, (near_end - max(first, today)).days + 1)
        else:
            parts.append((remaining, normal))

    if not forecast_days:
        raise WeatherUnavailableError(
            f"The next {season} season ({label}) is beyond the "
            f"{FORECAST_DAYS // 30}-month forecast"
        )

    weather = combine(parts)
    low, high = season_range(state, season)
    limited = []
    for i, feature in enumerate(WEATHER_FEATURES):
        value = float(np.clip(weather[feature], low[i], high[i]))
        if value != weather[feature]:
            limited.append(feature)
        weather[feature] = round(value, 2)

    normal_season = get_season_normal(state, season)
    delta = {f: round(weather[f] - normal_season[f], 2) for f in WEATHER_FEATURES}
    observed_days = past_days if observed is not None else 0
    forecast_share = forecast_days / total
    known_share = (observed_days + forecast_days) / total

    warning = None
    if known_share < 0.7:
        warning = (
            f"Only {known_share:.0%} of this season ({label}) can be observed or "
            "forecast yet. The rest assumes normal weather."
        )

    return {
        **weather,
        "season_period": label,
        "coverage_pct": round(forecast_share * 100, 1),
        "observed_pct": round(observed_days / total * 100, 1),
        "normal_pct": round((1 - known_share) * 100, 1),
        "forecast_horizon_days": max(0, ((start + (end - start) / 2) - today).days),
        "forecast_confidence": _confidence((observed_days + near_days) / total),
        "forecast_spread": {
            f: round(v, 2) for f, v in season_variation(state, season).items()
        },
        "limited_to_record": limited,
        "historical_baseline": {f: round(v, 2) for f, v in normal_season.items()},
        "historical_delta": delta,
        "historical_delta_pct": {
            f: round(delta[f] / abs(normal_season[f]) * 100, 1) for f in WEATHER_FEATURES
        },
        "warning": warning,
        "source": "Open-Meteo seasonal anomalies (ECMWF SEAS5) on NASA POWER normals",
        "attribution": "Weather data by Open-Meteo.com",
    }


def get_forecast_for_state(state: str, season: str) -> Dict[str, Any]:
    """Forecast weather for the current or next run of a season (cached)."""
    season = season.strip().upper()
    now = datetime.now()
    cache = _get_cache()
    key = f"{state}_{season}"
    entry = cache.get(key)
    if entry and now - datetime.fromisoformat(entry["cached_at"]) < CACHE_TTL:
        return copy.deepcopy(entry["forecast"])

    # Fail before calling the network if the state or season is unknown.
    season_range(state, season)
    result = build_season_forecast(
        state, season, _fetch_anomalies(*get_coordinates(state)), now.date()
    )
    result["state"], result["season"] = state, season
    cache[key] = {"cached_at": now.isoformat(), "forecast": result}
    _save_cache(cache)
    return copy.deepcopy(result)
