import pytest
from streamlit.testing.v1 import AppTest

import src.components.weather_data as wd

APP = str(wd.PROJECT_ROOT / "dashboard" / "app.py")


@pytest.fixture
def app():
    return AppTest.from_file(APP, default_timeout=120).run()


def click_predict(app):
    next(b for b in app.button if "Predict Yield" in b.label).click()
    return app.run()


def yield_cards(app):
    return [m for m in app.markdown if '<div class="yield-card">' in m.value]


def test_first_load_and_prediction_with_nasa_down(app, offline):
    assert not app.exception
    assert offline == []  # first load must not wait on the network

    click_predict(app)
    assert not app.exception
    assert not app.error
    assert len(yield_cards(app)) == 1


def test_no_prediction_when_weather_is_unavailable(app):
    app.radio[0].set_value("Next-Season Forecast (Open-Meteo)")
    click_predict(app)
    assert not app.exception
    assert any("Weather data is unavailable" in e.value for e in app.error)
    assert not yield_cards(app)


def test_all_state_risk_loads_only_on_request(app, monkeypatch, complete_weather):
    assert "States" not in [m.label for m in app.metric]
    monkeypatch.setattr(wd, "_fetch_nasa_power", lambda *a: complete_weather)
    next(t for t in app.toggle if "risk for all states" in t.label).set_value(True)
    app.run()
    assert not app.exception
    assert int(next(m for m in app.metric if m.label == "States").value) > 0


def test_model_tab_reports_held_out_metrics(app):
    values = {m.label: m.value for m in app.metric}
    assert values["R\u00b2 Score"] == "0.9165"
    assert any("10,000 records held out" in m.value for m in app.markdown)
