import pandas as pd

from scripts.clean_crop_data import clean


def source(rows):
    columns = ["state_name", "year", "season", "crop_name", "area", "production"]
    return pd.DataFrame(rows, columns=columns)


def test_cleaning_keeps_real_records_and_drops_the_rest():
    normal = [("Punjab", "2020-2021", "Rabi", "Wheat", 100.0, 500.0)] * 1200
    bad = [
        ("Punjab", "2020-2021", "Total", "Wheat", 100.0, 500.0),
        ("Punjab", "2020-2021", "Rabi", "Wheat", 100.0, 0.0),
        ("Punjab", "2020-2021", "Rabi", "Wheat", 100.0, None),
        ("Punjab", "2020-2021", "Rabi", "Wheat", 100.0, 50.0),
        ("Punjab", "2020-2021", "Rabi", "Wheat", 100.0, 5000.0),
        ("Punjab", "2020-2021", "Rabi", "Banana", 100.0, 500.0),
        ("Ladakh", "2020-2021", "Rabi", "Wheat", 100.0, 500.0),
    ]
    out = clean(source(normal + bad))
    assert len(out) == len(normal)
    first = out.iloc[0]
    assert (first["crop"], first["season"], first["crop_year"]) == ("WHEAT", "RABI", 2020)
    assert first["yield"] == 50.0  # 5 tonnes/ha is 50 quintals/ha


def test_merged_territory_keeps_the_project_name():
    name = "The Dadra And Nagar Haveli And Daman And Diu"
    out = clean(source([(name, "2020-2021", "Kharif", "Rice", 10.0, 20.0)] * 12))
    assert set(out["state"]) == {"Dadra And Nagar Haveli"}
