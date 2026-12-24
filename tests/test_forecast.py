from datetime import date

import numpy as np
import pytest

import src.components.forecast_data as fd
import src.components.season_weather as sw

TODAY = date(2026, 12, 25)
ZERO = dict.fromkeys(fd._VARIABLES, 0.0)
WINDOW = [sw.Month(2026, 12)] + [sw.Month(2027, m) for m in range(1, 7)]


def build(season, anomaly=ZERO, today=TODAY):
    return fd.build_season_forecast(
        "Punjab", season, {m: anomaly for m in WINDOW}, today
    )


@pytest.mark.parametrize("season", ["RABI", "SUMMER", "KHARIF", "AUTUMN", "WHOLE YEAR"])
def test_zero_anomaly_gives_normal_weather(season):
    """The forecast must be on the same scale as the training data."""
    forecast = build(season)
    normal = sw.get_season_normal("Punjab", season)
    for feature in sw.WEATHER_FEATURES:
        assert forecast[feature] == pytest.approx(normal[feature], rel=0.01)


def test_anomalies_shift_weather_the_right_way():
    normal = np.array([25.0, 2.0, 50.0, 18.0])
    out = fd.apply_anomaly(normal, {
        "temperature_2m_anomaly": 1.0, "precipitation_anomaly": 30.0,
        "dew_point_2m_anomaly": 0.0, "shortwave_radiation_anomaly": -60.0,
    }, days=30)
    assert out[0] == 26.0
    assert out[1] == pytest.approx(3.0)
    assert out[2] < 50.0  # warmer air with the same moisture is drier
    assert out[3] == pytest.approx(16.0)
    np.testing.assert_allclose(fd.apply_anomaly(normal, ZERO, 30), normal)


def test_shares_of_the_season():
    summer = build("SUMMER")
    assert summer["season_period"] == "Feb 2027 to May 2027"
    assert summer["coverage_pct"] == 100
    kharif = build("KHARIF")
    assert kharif["coverage_pct"] == pytest.approx(30 / 153 * 100, abs=0.1)
    assert kharif["forecast_confidence"] == "low"
    assert "normal weather" in kharif["warning"]


def test_observed_days_are_used(monkeypatch):
    calls = []

    def observed(state, start, end):
        calls.append((start, end))
        return np.array([18.0, 1.0, 50.0, 13.0])

    monkeypatch.setattr(fd, "_observed", observed)
    rabi = build("RABI")
    assert calls == [(date(2026, 11, 1), date(2026, 12, 24))]
    assert rabi["observed_pct"] == pytest.approx(54 / 151 * 100, abs=0.1)
    assert rabi["normal_pct"] == 0


def test_values_stay_within_the_record():
    low, high = sw.season_range("Punjab", "SUMMER")
    forecast = build("SUMMER", {**ZERO, "temperature_2m_anomaly": 15.0})
    assert forecast["mean_temperature"] == pytest.approx(high[0], abs=0.01)
    assert "mean_temperature" in forecast["limited_to_record"]


def test_season_beyond_the_forecast_is_an_error():
    with pytest.raises(sw.WeatherUnavailableError, match="Jul 2027 to Dec 2027"):
        build("WINTER", today=date(2027, 1, 1))


def test_forecast_is_cached(monkeypatch):
    calls = []
    monkeypatch.setattr(
        fd, "_fetch_anomalies", lambda *a: calls.append(a) or _covering_today()
    )
    first = fd.get_forecast_for_state("Punjab", "WHOLE YEAR")
    first["mean_temperature"] = -99  # callers must not be able to alter the cache
    assert fd.get_forecast_for_state("Punjab", "WHOLE YEAR")["mean_temperature"] != -99
    assert len(calls) == 1


def _covering_today():
    now = date.today()
    start = now.year * 12 + now.month - 1
    return {sw.Month(i // 12, i % 12 + 1): ZERO for i in range(start, start + 7)}
