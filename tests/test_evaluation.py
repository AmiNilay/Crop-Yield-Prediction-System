import json

import joblib
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

import src.components.data_ingestion as ingestion
import src.components.weather_data as wd
from src.components.fertilizer_data import enrich_dataframe_with_fertilizer
from src.components.irrigation_data import enrich_dataframe_with_irrigation
from src.utils.evaluation import (
    group_mean_baseline,
    per_crop_metrics,
    regression_metrics,
    split_train_test,
)

ROOT = wd.PROJECT_ROOT


@pytest.fixture(scope="module")
def dataset():
    return pd.read_csv(ROOT / "data" / "raw" / "crop_production_india.csv")


def test_training_uses_the_shared_split(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(ingestion, "DATA_PATH", str(ROOT / "data/raw/crop_production_india.csv"))
    step = ingestion.DataIngestion()
    step.config.train_data_path = str(tmp_path / "train.csv")
    step.config.test_data_path = str(tmp_path / "test.csv")
    step.config.raw_data_path = str(tmp_path / "raw.csv")
    _, test_path = step.initiate_data_ingestion()
    _, expected = split_train_test(dataset)
    pd.testing.assert_frame_equal(pd.read_csv(test_path), expected.reset_index(drop=True))


def test_published_metrics_match_the_shipped_model(dataset):
    """Metadata and website figures must be what the model scores today."""
    df = enrich_dataframe_with_weather_offline(dataset)
    train, test = split_train_test(df)
    assert not set(train.index) & set(test.index)
    X = joblib.load(ROOT / "models" / "preprocessor.pkl").transform(test)
    booster = xgb.Booster()
    booster.load_model(str(ROOT / "models" / "model.json"))
    pred = booster.predict(xgb.DMatrix(np.asarray(X, dtype=np.float32)))

    published = json.loads((ROOT / "models" / "model_metadata.json").read_text("utf-8"))["evaluation"]
    overall = regression_metrics(test["yield"], pred)
    assert overall == pytest.approx(published["test_metrics"], abs=0.01)
    baseline = regression_metrics(test["yield"], group_mean_baseline(train, test))
    assert baseline["r2"] == pytest.approx(published["baseline"]["r2"], abs=0.001)
    for crop, m in per_crop_metrics(test["crop"], test["yield"], pred).items():
        assert m == pytest.approx(published["per_crop"][crop], abs=0.01), crop

    text = (ROOT / "docs" / "site-data.js").read_text("utf-8")
    site = json.loads(text[text.index("{"):].rstrip().rstrip(";"))
    assert site["overall"]["r2"] == published["test_metrics"]["r2"]
    for crop, m in site["crops"].items():
        assert m == {k: published["per_crop"][crop][k] for k in m}


def enrich_dataframe_with_weather_offline(df):
    df = wd.enrich_dataframe_with_weather(df.copy())
    return enrich_dataframe_with_fertilizer(enrich_dataframe_with_irrigation(df))
