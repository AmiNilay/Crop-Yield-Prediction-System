import json
import math

import pandas as pd
import pytest

import src.components.season_weather as sw
import src.components.weather_data as wd


def test_season_months_follow_the_crop_year():
    label = lambda season: sw.season_label(sw.season_months(season, 2014))
    assert label("KHARIF") == "Jun 2014 to Oct 2014"
    assert label("RABI") == "Nov 2014 to Mar 2015"
    assert label("SUMMER") == "Feb 2015 to May 2015"
    assert label("WINTER") == "Jul 2014 to Dec 2014"
    assert label("WHOLE YEAR") == "Jun 2014 to May 2015"


def test_rain_is_a_total_and_the_rest_are_averages():
    weather = sw.combine([(10, [20.0, 2.0, 50.0, 10.0]), (30, [24.0, 0.0, 70.0, 18.0])])
    assert list(weather.values()) == [23.0, 20.0, 65.0, 16.0]


def test_every_dashboard_selection_has_weather(offline):
    schema = json.loads(
        (wd.PROJECT_ROOT / "models" / "feature_schema.json").read_text("utf-8")
    )
    for state in schema["unique_state"]:
        for season in schema["unique_season"]:
            for year in schema["unique_crop_year"]:
                assert wd.is_complete_weather(sw.get_season_weather(state, season, year))
    assert offline == []


def test_dataset_enrichment_keeps_rows_and_needs_no_network(offline):
    df = pd.read_csv(wd.PROJECT_ROOT / "data" / "raw" / "crop_production_india.csv")
    out = sw.add_season_weather(df)
    pd.testing.assert_frame_equal(out[df.columns], df)
    assert not out[sw.WEATHER_FEATURES].isna().any().any()
    assert offline == []


def test_seasons_differ_within_a_state():
    kharif = sw.get_season_weather("Punjab", "KHARIF", 2014)
    rabi = sw.get_season_weather("Punjab", "RABI", 2014)
    assert kharif["mean_temperature"] > rabi["mean_temperature"] + 10


def test_unknown_state_or_season_is_an_error():
    with pytest.raises(sw.WeatherUnavailableError):
        sw.get_season_weather("Atlantis", "RABI", 2014)
    with pytest.raises(sw.WeatherUnavailableError):
        sw.get_season_weather("Punjab", "MONSOON", 2014)


def test_calendar_year_uses_bundled_records(offline):
    assert wd.is_complete_weather(wd.get_weather_for_state("Punjab", year=2014))
    assert offline == []


def test_incomplete_response_raises_and_is_not_cached(monkeypatch, complete_weather):
    bad = {**complete_weather, "mean_solar_radiation": math.nan}
    monkeypatch.setattr(wd, "_fetch_nasa_power", lambda *a: bad)
    with pytest.raises(sw.WeatherUnavailableError):
        wd.get_weather_for_state("Punjab")
    assert "Punjab_LATEST" not in wd._get_cache()


def test_incomplete_entries_on_disk_are_ignored(complete_weather):
    wd.CACHE_PATH.write_text(
        json.dumps({
            "A_LATEST": {**complete_weather, "mean_temperature": math.nan},
            "B_LATEST": complete_weather,
        })
    )
    assert list(wd._load_cache()) == ["B_LATEST"]
