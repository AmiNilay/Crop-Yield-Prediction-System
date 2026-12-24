"""Shared fixtures. No test may touch the network or write the real cache."""

import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src.components.forecast_data as forecast_data
import src.components.weather_data as weather_data

COMPLETE = {
    "mean_temperature": 24.0,
    "total_precipitation": 700.0,
    "mean_relative_humidity": 55.0,
    "mean_solar_radiation": 17.0,
}


@pytest.fixture
def complete_weather():
    return copy.deepcopy(COMPLETE)


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """Fail every request, record the attempts, and isolate both caches."""
    attempts = []

    def no_network(*args, **kwargs):
        attempts.append(args)
        raise ConnectionError("network disabled in tests")

    monkeypatch.setattr("requests.get", no_network)
    monkeypatch.setattr(weather_data, "_RATE_LIMIT_SLEEP", 0)
    for module, name in (
        (weather_data, "weather_cache.json"),
        (forecast_data, "forecast_cache.json"),
    ):
        monkeypatch.setattr(module, "CACHE_DIR", tmp_path)
        monkeypatch.setattr(module, "CACHE_PATH", tmp_path / name)
        module.clear_cache()
    yield attempts
    weather_data.clear_cache()
    forecast_data.clear_cache()
