"""
src/components/weather_data.py

Annual weather from NASA POWER, used by the weather risk panel and the
/weather endpoint. The yield model uses growing-season weather instead: see
season_weather.py.

  - get_weather_for_state(state, year): a calendar year. Years in the bundled
    monthly records need no network.
  - get_weather_for_state(state): the last 365 days, fetched and cached in
    data/processed/weather_cache.json.
"""

import json
import logging
import math
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import requests

from src.components.season_weather import (
    Month,
    WeatherUnavailableError,
    combine,
    month_values,
)
from src.utils.geo_coords import get_coordinates

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
CACHE_DIR: Path = PROJECT_ROOT / "data" / "processed"
CACHE_PATH: Path = CACHE_DIR / "weather_cache.json"

# NASA POWER API
POWER_BASE: str = "https://power.larc.nasa.gov/api/temporal/daily/point"
POWER_PARAMS: Dict[str, str] = {
    "T2M": "mean_temperature",
    "PRECTOTCORR": "total_precipitation",
    "RH2M": "mean_relative_humidity",
    "ALLSKY_SFC_SW_DWN": "mean_solar_radiation",
}
POWER_COMMUNITY: str = "AG"

WEATHER_FEATURES: List[str] = list(POWER_PARAMS.values())

# Trailing period for dashboard/API mode
_TRAILING_DAYS: int = 365
_TODAY: datetime = datetime.now()
_TRAILING_START: datetime = _TODAY - timedelta(days=_TRAILING_DAYS)
PERIOD_LABEL: str = f"{_TRAILING_START.strftime('%Y-%m-%d')} to {_TODAY.strftime('%Y-%m-%d')}"

# API request settings
_REQUEST_TIMEOUT: int = 60

# Normalization constants (daily -> annual/mean)
_DAILY_TO_MM_YEAR: float = 365.25  # mm/day -> mm/year


# ---------------------------------------------------------------------------
#  Cache management
# ---------------------------------------------------------------------------

def is_complete_weather(entry: Dict[str, Any]) -> bool:
    """True if every weather feature is present and a finite number."""
    return all(
        isinstance(entry.get(feat), (int, float)) and math.isfinite(entry[feat])
        for feat in WEATHER_FEATURES
    )


def _load_cache() -> Dict[str, Dict[str, float]]:
    """Load the runtime cache, dropping incomplete entries."""
    if not CACHE_PATH.exists():
        return {}
    try:
        entries = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        return {k: v for k, v in entries.items() if is_complete_weather(v)}
    except Exception as exc:
        logger.warning("Failed to load weather cache %s: %s", CACHE_PATH, exc)
        return {}


def _save_cache(cache: Dict[str, Dict[str, float]]) -> None:
    """Persist weather cache to disk."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2, default=str)
        logger.info("Saved weather cache: %d entries to %s", len(cache), CACHE_PATH)
    except Exception as exc:
        logger.error("Failed to save weather cache: %s", exc)


# Module-level cache
_weather_cache: Optional[Dict[str, Dict[str, float]]] = None


def _get_cache() -> Dict[str, Dict[str, float]]:
    """Get or initialize the module-level weather cache."""
    global _weather_cache
    if _weather_cache is None:
        _weather_cache = _load_cache()
    return _weather_cache


def clear_cache() -> None:
    """Clear the in-memory cache (useful for testing)."""
    global _weather_cache
    _weather_cache = None


# ---------------------------------------------------------------------------
#  NASA POWER API fetcher
# ---------------------------------------------------------------------------

def _fetch_nasa_power(
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
) -> Dict[str, float]:
    """Fetch daily weather data from NASA POWER and aggregate.

    Args:
        lat: Latitude
        lon: Longitude
        start_date: YYYYMMDD format
        end_date: YYYYMMDD format

    Returns:
        Dict with 4 weather features:
          - mean_temperature (°C)
          - total_precipitation (mm/year)
          - mean_relative_humidity (%)
          - mean_solar_radiation (MJ/m²/day)
    """
    params_str = ",".join(POWER_PARAMS.keys())

    url = (
        f"{POWER_BASE}"
        f"?parameters={params_str}"
        f"&community={POWER_COMMUNITY}"
        f"&longitude={lon:.4f}&latitude={lat:.4f}"
        f"&start={start_date}&end={end_date}"
        f"&format=JSON"
    )

    response = requests.get(url, timeout=_REQUEST_TIMEOUT)
    response.raise_for_status()
    data = response.json()

    properties = data.get("properties", {}).get("parameter", {})

    # Extract daily values for each parameter
    result: Dict[str, float] = {}
    for nasa_param, feature_name in POWER_PARAMS.items():
        daily_data = properties.get(nasa_param, {})

        if not daily_data:
            logger.warning("No data for parameter %s", nasa_param)
            result[feature_name] = np.nan
            continue

        # Filter out fill values (-999, -999.0, etc.)
        values = []
        for date_key, val in daily_data.items():
            if val is not None and val > -990:
                values.append(float(val))

        if not values:
            result[feature_name] = np.nan
            continue

        if nasa_param == "PRECTOTCORR":
            # Daily precipitation (mm/day) -> annual total (mm/year)
            result[feature_name] = float(np.mean(values)) * _DAILY_TO_MM_YEAR
        else:
            result[feature_name] = float(np.mean(values))

    return result


def _fetch_and_cache(
    cache_key: str,
    state: str,
    start_date: str,
    end_date: str,
    cache: Dict[str, Dict[str, float]],
) -> Dict[str, float]:
    """Fetch weather for a (state, period) combo and cache it.

    Args:
        cache_key: Cache key (e.g., "Punjab_2005" or "Punjab_LATEST")
        state: Indian state name
        start_date: YYYYMMDD
        end_date: YYYYMMDD
        cache: The mutable cache dict

    Returns:
        Weather feature dict
    """
    lat, lon = get_coordinates(state)

    logger.info(
        "Fetching NASA POWER for %s (%.2f, %.2f) [%s -> %s]",
        state, lat, lon, start_date, end_date,
    )

    features = _fetch_nasa_power(lat, lon, start_date, end_date)
    if not is_complete_weather(features):
        raise WeatherUnavailableError(
            f"NASA POWER returned incomplete data for {state} "
            f"({start_date}-{end_date})"
        )

    # Store in cache
    cache[cache_key] = {
        **features,
        "_lat": lat,
        "_lon": lon,
        "_start": start_date,
        "_end": end_date,
        "_cached_at": datetime.now().isoformat(),
    }

    return features


def _extract_features(cache_entry: Dict[str, Any]) -> Dict[str, float]:
    """Extract just the 4 weather features from a cache entry."""
    return {k: cache_entry[k] for k in WEATHER_FEATURES if k in cache_entry}


# ---------------------------------------------------------------------------
#  Public API — single state fetch
# ---------------------------------------------------------------------------

def get_weather_for_state(
    state: str,
    year: Optional[int] = None,
    force_refresh: bool = False,
) -> Dict[str, float]:
    """Get weather data for a single state.

    Args:
        state: Indian state name
        year: Specific year (e.g., 2005). If None, uses trailing 365 days.
        force_refresh: If True, bypass cache and fetch fresh data.

    Returns:
        Dict with 4 weather features.
    """
    cache = _get_cache()

    if year is not None:
        if not force_refresh:
            try:
                months = [Month(year, m) for m in range(1, 13)]
                return combine([(m.days, month_values(state, m)) for m in months])
            except WeatherUnavailableError:
                pass  # not in the bundled records: fetch it
        cache_key = f"{state}_{year}"
        start_date = f"{year}0101"
        end_date = f"{year}1231"
    else:
        cache_key = f"{state}_LATEST"
        end_dt = datetime.now()
        start_dt = end_dt - timedelta(days=_TRAILING_DAYS)
        start_date = start_dt.strftime("%Y%m%d")
        end_date = end_dt.strftime("%Y%m%d")

    # Check cache
    if not force_refresh and cache_key in cache:
        logger.debug("Weather cache hit: %s", cache_key)
        return _extract_features(cache[cache_key])

    # Fetch fresh
    features = _fetch_and_cache(cache_key, state, start_date, end_date, cache)

    # Persist after each fetch (so partial progress is saved)
    _save_cache(cache)

    return features
