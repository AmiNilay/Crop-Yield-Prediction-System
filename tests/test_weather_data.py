import json
import math

import pandas as pd
import pytest

import src.components.weather_data as wd


def test_bundled_history_covers_every_dashboard_selection(offline):
    schema = json.loads(
        (wd.PROJECT_ROOT / "models" / "feature_schema.json").read_text("utf-8")
    )
    cache = wd._load_cache()
    missing = [
        f"{state}_{year}"
        for state in schema["unique_state"]
        for year in schema["unique_crop_year"]
        if f"{state}_{year}" not in cache
    ]
    assert missing == []


def test_dataset_enrichment_needs_no_network(offline):
    df = pd.read_csv(wd.PROJECT_ROOT / "data" / "raw" / "crop_production_india.csv")
    out = wd.enrich_dataframe_with_weather(df)
    assert len(out) == len(df)
    assert not out[wd.WEATHER_FEATURES].isna().any().any()
    assert offline == []


def test_failed_batch_fetch_is_retried(offline, monkeypatch, complete_weather):
    def frame():
        return pd.DataFrame({"state": ["Punjab"], "crop_year": [1990]})

    assert wd.enrich_dataframe_with_weather(frame())["mean_temperature"].isna().all()
    monkeypatch.setattr(wd, "_fetch_nasa_power", lambda *a: complete_weather)
    assert wd.enrich_dataframe_with_weather(frame())["mean_temperature"][0] == 24.0


def test_incomplete_response_raises_and_is_not_cached(monkeypatch, complete_weather):
    bad = {**complete_weather, "mean_solar_radiation": math.nan}
    monkeypatch.setattr(wd, "_fetch_nasa_power", lambda *a: bad)
    with pytest.raises(wd.WeatherUnavailableError):
        wd.get_weather_for_state("Punjab", year=1990)
    assert "Punjab_1990" not in wd._get_cache()


def test_incomplete_entries_on_disk_are_ignored(complete_weather):
    wd.CACHE_PATH.write_text(
        json.dumps({
            "Punjab_1990": {**complete_weather, "mean_temperature": math.nan},
            "Punjab_1991": complete_weather,
        })
    )
    cache = wd._load_cache()
    assert "Punjab_1990" not in cache
    assert "Punjab_1991" in cache
