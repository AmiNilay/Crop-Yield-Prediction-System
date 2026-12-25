"""Build the training data from the government's district crop statistics.

Usage: python scripts/clean_crop_data.py path/to/crop-wise-area-production-yield.csv

The input is the "Crop Wise Area Production Yield" file (1997-98 to 2022-23) from
https://ckandev.indiadataportal.com/dataset/area-production-yield-apy, compiled by
the Directorate of Economics and Statistics, Ministry of Agriculture.
"""

import sys
from pathlib import Path

import pandas as pd

OUTPUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "crop_production_india.csv"

CROPS = [
    "ARHAR/TUR", "DRY CHILLIES", "GRAM", "GROUNDNUT", "JOWAR", "MAIZE",
    "MOONG(GREEN GRAM)", "ONION", "POTATO", "RAPESEED &MUSTARD", "RICE",
    "SESAMUM", "SUNFLOWER", "URAD", "WHEAT",
]
# The source merges Daman and Diu into this territory for every year.
STATE_NAMES = {"The Dadra And Nagar Haveli And Daman And Diu": "Dadra And Nagar Haveli"}
# About five records a year, and the project has no weather for it.
SKIPPED_STATES = ["Ladakh"]

MAX_RATIO = 5        # times above or below the usual yield for the group
MIN_GROUP = 10       # records needed before a group's own median is trusted
TOP_QUANTILE = 0.999  # above this, a crop's yields are entry errors


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Return the project's columns, with yield in quintals per hectare."""
    df = pd.DataFrame({
        "state": raw["state_name"].str.strip().replace(STATE_NAMES),
        "crop_year": raw["year"].str[:4].astype(int),
        "season": raw["season"].str.strip().str.upper(),
        "crop": raw["crop_name"].str.strip().str.upper(),
        "area": raw["area"],
        "production": raw["production"],
    })
    # "Total" rows repeat the other seasons added together.
    df = df[df["crop"].isin(CROPS) & (df["season"] != "TOTAL")]
    df = df[~df["state"].isin(SKIPPED_STATES)]
    # Missing harvests are blank up to 2019-20 and mostly zero after it.
    df = df[(df["area"] > 0) & (df["production"] > 0)]
    df["yield"] = df["production"] / df["area"] * 10  # tonnes/ha to quintals/ha

    # Drop likely entry errors. Judging each record against its own crop, state
    # and season keeps genuinely high yields, such as Punjab wheat.
    group = df.groupby(["crop", "state", "season"])["yield"]
    by_crop = df.groupby("crop")["yield"]
    usual = group.transform("median").where(
        group.transform("size") >= MIN_GROUP, by_crop.transform("median")
    )
    keep = (
        df["yield"].between(usual / MAX_RATIO, usual * MAX_RATIO)
        & (df["yield"] <= by_crop.transform("quantile", TOP_QUANTILE))
    )
    df = df[keep]
    return df.round({"area": 2, "production": 2, "yield": 4}).reset_index(drop=True)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    df = clean(pd.read_csv(sys.argv[1], low_memory=False))
    df.to_csv(OUTPUT, index=False)
    print(
        f"{OUTPUT}: {len(df):,} rows, {df['crop_year'].min()}-{df['crop_year'].max()}, "
        f"{df['crop'].nunique()} crops, {df['state'].nunique()} states"
    )


if __name__ == "__main__":
    main()
