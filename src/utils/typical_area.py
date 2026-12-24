"""Typical district crop area, used as the model's area input.

The model learned from whole districts, so a farm-sized area makes it
underestimate yields. The website, dashboard and API all use this instead.
"""

from functools import lru_cache
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "crop_production_india.csv"
DEFAULT_AREA = 1100.0  # median of the training data, if the file is missing


@lru_cache(maxsize=1)
def _load():
    if not DATA_PATH.exists():
        return None
    return pd.read_csv(DATA_PATH, usecols=["crop", "state", "season", "area"])


def typical_area(crop: str, state: str, season: str) -> float:
    """Median recorded area in hectares for a crop, state and season.

    Falls back to the median for the crop, then for all records.
    """
    df = _load()
    if df is None:
        return DEFAULT_AREA
    of_crop = df[df["crop"] == crop]
    exact = of_crop[(of_crop["state"] == state) & (of_crop["season"] == season)]
    for rows in (exact, of_crop, df):
        if not rows.empty:
            return float(rows["area"].median())
    return DEFAULT_AREA
