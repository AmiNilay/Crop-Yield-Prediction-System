import json
import math

import pytest
from fastapi.testclient import TestClient

import api.main as main

BASE = {
    "crop": "POTATO", "state": "Punjab", "season": "RABI",
    "crop_year": 2014, "area": 1.0,
}


@pytest.fixture
def client():
    with TestClient(main.app) as c:
        yield c


def predict(client, query="", **changes):
    return client.post(f"/api/v1/predict{query}", json={**BASE, **changes})


@pytest.mark.parametrize(
    "changes",
    [
        {"crop": "Potato"}, {"crop": " potato "}, {"state": "punjab"},
        {"state": "PUNJAB "}, {"season": "rabi"},
    ],
)
def test_spelling_does_not_change_the_prediction(client, changes):
    expected = predict(client).json()
    response = predict(client, **changes)
    assert response.status_code == 200
    assert response.json() == expected


def test_crop_reaches_the_model(client):
    potato = predict(client, crop="potato").json()["predicted_yield"]
    baseline = predict(client, crop="ARHAR/TUR").json()["predicted_yield"]
    assert potato > 5 * baseline


@pytest.mark.parametrize("field", ["crop", "state", "season"])
def test_unknown_value_is_rejected(client, field):
    response = predict(client, **{field: "nonsense"})
    assert response.status_code == 422
    assert field in response.json()["detail"]


@pytest.mark.parametrize(
    "query,source,function",
    [
        ("", "historical", "get_season_weather"),
        ("?forecast=true", "forecast", "get_forecast_for_state"),
    ],
)
@pytest.mark.parametrize("failure", ["error", "nan", "missing"])
def test_no_prediction_without_weather(
    client, monkeypatch, complete_weather, query, source, function, failure
):
    def broken(*args, **kwargs):
        if failure == "error":
            raise ConnectionError("down")
        if failure == "nan":
            return {**complete_weather, "mean_temperature": math.nan}
        del complete_weather["mean_temperature"]
        return complete_weather

    monkeypatch.setattr(main, function, broken)
    response = predict(client, query)
    assert response.status_code == 503
    assert source in response.json()["detail"]
    assert "predicted_yield" not in response.json()


def test_forecast_prediction_is_labelled_forecast(
    client, monkeypatch, complete_weather
):
    monkeypatch.setattr(
        main, "get_forecast_for_state", lambda *a, **k: complete_weather
    )
    body = predict(client, "?forecast=true").json()
    assert body["weather_source"] == "forecast"
    assert body["weather"] == complete_weather
    assert body["crop_year"] == 2022
    assert body["yield_delta"] == pytest.approx(
        body["predicted_yield"] - body["normal_yield"], abs=0.001
    )


def test_past_weather_matches_the_season(client):
    body = predict(client).json()
    assert body["season_period"] == "Nov 2014 to Mar 2015"
    shown = client.get(
        "/api/v1/weather", params={"state": "Punjab", "year": 2014, "season": "RABI"}
    ).json()
    assert shown["weather"] == body["weather"]


def test_every_estimate_matches_the_website(client):
    text = (main.PROJECT_ROOT / "docs" / "site-data.js").read_text("utf-8")
    site = json.loads(text[text.index("{"):text.rindex("}") + 1])
    checked = 0
    for crop, states in site["combos"].items():
        for state, seasons in states.items():
            for season, values in seasons.items():
                body = predict(
                    client, crop=crop, state=state, season=season, crop_year=site["year"]
                ).json()
                assert body["predicted_yield"] == pytest.approx(values[3], abs=0.0501)
                checked += 1
    assert checked > 700


def test_farm_area_only_changes_the_total(client):
    small, large = (predict(client, area=a).json() for a in (1.0, 20.0))
    assert small["predicted_yield"] == large["predicted_yield"]
    assert large["total_harvest"] == pytest.approx(20 * large["predicted_yield"], abs=0.01)


def test_swagger_example_works(client):
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    example = schema["components"]["schemas"]["PredictionRequest"]["example"]
    body = client.post("/api/v1/predict", json=example).json()
    assert body["irrigation_source"] == body["npk_source"] == "state-avg"
    assert round(body["predicted_yield"], 1) == 41.0
