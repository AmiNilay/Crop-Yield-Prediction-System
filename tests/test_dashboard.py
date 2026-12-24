import json
import sys
from datetime import date

import pytest
from streamlit.testing.v1 import AppTest

import src.components.forecast_data as fd
import src.components.season_weather as sw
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


def test_forecast_prediction_shows_the_forecast_season(app, monkeypatch):
    zero = dict.fromkeys(fd._VARIABLES, 0.0)
    now = date.today()
    start = now.year * 12 + now.month - 1
    months = [sw.Month(i // 12, i % 12 + 1) for i in range(start, start + 7)]
    monkeypatch.setattr(fd, "_fetch_anomalies", lambda *a: dict.fromkeys(months, zero))

    next(s for s in app.selectbox if s.label == "Season").select("WHOLE YEAR")
    app.radio[0].set_value("Next-Season Forecast (Open-Meteo)")
    click_predict(app)
    assert not app.exception
    assert not app.error
    period = sw.season_label(sw.current_or_next_season("WHOLE YEAR", now))
    assert period in yield_cards(app)[0].value
    assert any("assumed normal" in c.value for c in app.caption)


def test_explanation_is_exact_and_repeatable(app):
    def explain():
        click_predict(app)
        assert not app.exception
        values = {m.label: m.value for m in app.metric}
        table = next(d.value for d in app.dataframe if "SHAP Value" in d.value)
        return values, table

    values, table = explain()
    assert values["Baseline"] == "23.54 q/ha"
    predicted = values["Final Prediction"].split()[0]
    assert f"<h2>{float(predicted):.1f}</h2>" in yield_cards(app)[0].value
    total = 23.54 + table["SHAP Value"].sum()
    assert total == pytest.approx(float(predicted), abs=0.05)

    again, table_again = explain()
    assert again == values
    assert table_again.equals(table)


@pytest.mark.parametrize("crop, state, season", [
    ("RICE", "Punjab", "KHARIF"),
    ("POTATO", "West Bengal", "RABI"),
    ("SUNFLOWER", "Karnataka", "RABI"),
])
def test_matches_the_website(app, crop, state, season):
    text = (wd.PROJECT_ROOT / "docs" / "site-data.js").read_text("utf-8")
    site = json.loads(text[text.index("{"):text.rindex("}") + 1])
    estimate = site["combos"][crop][state][season][3]

    for label, value in (("Crop", crop), ("State", state), ("Season", season)):
        next(s for s in app.selectbox if s.label == label).set_value(value)
    click_predict(app)
    assert f"<h2>{estimate:,.1f}</h2>" in yield_cards(app)[0].value

    # Farm area only changes the total harvest.
    next(n for n in app.number_input if n.label.startswith("Area")).set_value(20.0)
    click_predict(app)
    card = yield_cards(app)[0].value
    assert f"<h2>{estimate:,.1f}</h2>" in card
    assert "from 20.0" in card


def test_reloads_when_files_change_under_a_running_process(app, monkeypatch):
    """Streamlit Cloud updates files without restarting the process."""
    saved = {n: m for n, m in sys.modules.items() if n.split(".")[0] == "src"}
    try:
        monkeypatch.setattr(sys.modules["src"], "LOADED_VERSION", "previous")
        app.run()
        assert not app.exception
        assert sys.modules["src"] is not saved["src"]
        assert sys.modules["src.components.forecast_data"] is not fd
    finally:
        sys.modules.update(saved)
