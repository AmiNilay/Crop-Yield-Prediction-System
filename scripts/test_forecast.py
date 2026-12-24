"""Print the live forecast for one state, all seasons.

Usage: python scripts/test_forecast.py [state]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.components.forecast_data import get_forecast_for_state
from src.components.season_weather import SEASONS, WEATHER_FEATURES

state = sys.argv[1] if len(sys.argv) > 1 else "Punjab"
for season in SEASONS:
    try:
        fc = get_forecast_for_state(state, season)
    except Exception as exc:
        print(f"\n{season}: {exc}")
        continue
    print(
        f"\n{season}, {fc['season_period']}: {fc['forecast_confidence']} confidence "
        f"({fc['observed_pct']:.0f}% observed, {fc['coverage_pct']:.0f}% forecast, "
        f"{fc['normal_pct']:.0f}% normal)"
    )
    for feature in WEATHER_FEATURES:
        print(f"  {feature}: {fc[feature]} (normal {fc['historical_baseline'][feature]})")
