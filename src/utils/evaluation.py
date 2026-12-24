"""Held-out split and metrics shared by training, scripts and the dashboard.

Every reported number must come from rows the model did not train on, so the
split is defined once, here.
"""

from typing import Any, Dict, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

SPLIT_SEED: int = 42
TEST_SIZE: float = 0.2


def split_train_test(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split the dataset 80/20, stratified by crop.

    The result depends on row order, so pass the dataset in file order.
    """
    return train_test_split(
        df, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=df["crop"]
    )


def regression_metrics(y_true: Sequence, y_pred: Sequence) -> Dict[str, float]:
    """RMSE, MAE, R2 and MAPE (%), rounded for reporting."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = y_true > 0.01
    mape = (
        float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
        if mask.any()
        else 0.0
    )
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mape": round(mape, 2),
    }


def per_crop_metrics(
    crops: Sequence, y_true: Sequence, y_pred: Sequence
) -> Dict[str, Dict[str, Any]]:
    """Metrics within each crop, plus row count and mean yield."""
    frame = pd.DataFrame(
        {"crop": np.asarray(crops), "y": np.asarray(y_true), "p": np.asarray(y_pred)}
    )
    return {
        str(crop): {
            "n": len(g),
            "mean_yield": round(float(g["y"].mean()), 2),
            **regression_metrics(g["y"], g["p"]),
        }
        for crop, g in frame.groupby("crop")
        if len(g) >= 2
    }


def group_mean_baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Predict each row's crop/state/season average, or crop average if unseen."""
    keys = ["crop", "state", "season"]
    means = train.groupby(keys)["yield"].mean().rename("_mean")
    by_crop = test["crop"].map(train.groupby("crop")["yield"].mean())
    return test.join(means, on=keys)["_mean"].fillna(by_crop).to_numpy()
