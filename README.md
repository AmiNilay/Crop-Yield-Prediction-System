# Crop Yield Prediction System

Estimates the yield of 15 crops across 33 Indian states and union territories, in quintals per hectare. It has a Streamlit dashboard, a REST API and a project website, and it explains each prediction with SHAP.

[Open the dashboard](https://crop-yield-predictor-system.streamlit.app) · [Report a problem](https://github.com/AmiNilay/Crop-Yield-Prediction-System/issues)

![Dashboard showing a rice prediction for Punjab](docs/screenshots/tab1_prediction.jpg)

## What it does

You choose a crop, state, season, year and farm area. The app adds weather, irrigation and fertiliser figures for that state, and an XGBoost model returns a yield estimate.

- **Dashboard:** prediction, SHAP explanation, data charts and model accuracy, in four tabs.
- **API:** 14 endpoints for predictions, weather, forecasts, risk and reference data.
- **Website:** a quick estimator in English, Hindi and Bengali, in [docs/](docs/).

## Accuracy

Measured on 10,000 records held out from training (20%, stratified by crop).

| Metric | Model | Simple average* |
|---|---|---|
| R² | 0.917 | 0.897 |
| RMSE (q/ha) | 12.07 | 13.43 |
| MAE (q/ha) | 5.57 | 5.74 |
| MAPE | 40.8% | 34.3% |

\* The average training yield for the same crop, state and season.

The high overall R² comes mostly from telling crops apart: potatoes yield far more than pulses. Within one crop, the model explains much less:

| Crop | Test records | Average yield (q/ha) | MAE (q/ha) | R² |
|---|---|---|---|---|
| Onion | 546 | 115.0 | 22.0 | 0.76 |
| Potato | 537 | 127.7 | 26.2 | 0.75 |
| Wheat | 596 | 21.4 | 4.5 | 0.67 |
| Rapeseed and mustard | 585 | 7.6 | 2.1 | 0.56 |
| Rice | 1,167 | 20.0 | 4.9 | 0.54 |
| Maize | 1,055 | 21.3 | 6.0 | 0.54 |
| Dry chillies | 506 | 12.4 | 4.3 | 0.51 |
| Sunflower | 430 | 9.1 | 3.1 | 0.43 |
| Groundnut | 672 | 11.7 | 3.1 | 0.31 |
| Sesamum | 682 | 3.9 | 1.5 | 0.24 |
| Moong | 784 | 4.6 | 1.5 | 0.23 |
| Urad | 747 | 4.8 | 1.5 | 0.21 |
| Jowar | 557 | 10.0 | 3.4 | 0.20 |
| Gram | 564 | 8.1 | 2.2 | 0.18 |
| Arhar (tur) | 572 | 7.8 | 2.9 | -0.03 |

### Limits

- **State level, not field level.** Weather, irrigation and fertiliser are state averages.
- **Records end in 2014.** Later varieties and practices are not reflected.
- **Overrides are not advice.** You can enter your own irrigation and NPK values, but the model only saw one value per state. It cannot tell you what more water or fertiliser would add.
- **Forecast mode is experimental.** The model was trained on full-year weather and forecast mode gives it one season's weather. It uses a single forecast run, and seasons beyond the 180-day window return an error.
- **Four territories use fallback inputs.** Andaman and Nicobar Islands, Chandigarh, Dadra and Nagar Haveli, and Puducherry use weather from the centre of India and default irrigation.

## Quick start

You need Python 3.10 or later. The dataset, trained model and past weather are all in the repository.

```bash
git clone https://github.com/AmiNilay/Crop-Yield-Prediction-System.git
cd Crop-Yield-Prediction-System
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

| To run | Command | Opens at |
|---|---|---|
| Dashboard | `streamlit run dashboard/app.py` | http://localhost:8501 |
| API | `python -m uvicorn api.main:app --port 8000` | http://localhost:8000/docs |
| Website | `python -m http.server 8080 --directory docs` | http://localhost:8080 |

### Run the tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests need no network connection. They also check that the published metrics match the shipped model.

### Retrain the model

Run these in order. The last four steps keep the schema, metrics and website in step with the new model.

```bash
python -m src.pipeline.train_pipeline
python scripts/rebuild_schema.py
python scripts/verify_match.py
python scripts/compute_metrics.py
python scripts/build_site_data.py
```

## API

```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -H "Content-Type: application/json" \
  -d '{"crop": "Rice", "state": "Punjab", "season": "Kharif", "crop_year": 2014, "area": 500}'
```

Response (shortened):

```json
{
  "predicted_yield": 26.6809,
  "crop": "RICE",
  "state": "Punjab",
  "season": "KHARIF",
  "weather_source": "historical",
  "irrigation_pct": 94.0,
  "irrigation_source": "state-avg",
  "npk_consumption": 248.0,
  "npk_source": "state-avg",
  "unit": "Quintal/Hectare"
}
```

Optional fields are `irrigation_pct` (0–100) and `npk_kg_per_ha` (0–500). Add `?forecast=true` to use forecast weather. Names are not case-sensitive. An unknown name returns 422, and unavailable weather returns 503.

| Method | Endpoint | Returns |
|---|---|---|
| POST | `/api/v1/predict` | Yield estimate |
| GET | `/api/v1/health` | Whether the model is loaded |
| GET | `/api/v1/model/info` | Model metadata |
| GET | `/api/v1/model/metrics` | Accuracy, overall and per crop |
| GET | `/api/v1/crops`, `/states`, `/seasons` | Supported values |
| GET | `/api/v1/weather?state=X&year=Y` | Weather for a year, or the last 365 days |
| GET | `/api/v1/forecast?state=X&season=Y` | Seasonal forecast |
| GET | `/api/v1/irrigation?state=X` | Irrigation coverage |
| GET | `/api/v1/fertilizer?state=X`, `/fertilizer/all` | NPK use |
| GET | `/api/v1/risk?state=X`, `/risk/all` | Weather risk alerts |

## How it works

1. **Data.** 50,000 records sampled from a district-level dataset covering 1997–2014. Production is dropped, because yield is calculated from it.
2. **Features.** Crop, state, season, year and area, plus four weather values, irrigation and NPK. Encoding turns these 11 inputs into 59 features.
3. **Model.** XGBoost regression, tuned with a 16-combination grid search and 3-fold cross-validation.
4. **Explanation.** SHAP shows how much each feature moved a prediction.

```
api/                  FastAPI service
dashboard/            Streamlit app
data/raw/             Crop, irrigation and fertiliser data
data/weather_history.json   NASA POWER weather for every state and year
docs/                 Project website
models/               Trained model, preprocessor, schema and metrics
scripts/              Schema, metrics, website data and checks
src/components/       Data loading, weather, forecast, risk and training
src/pipeline/         Training and prediction pipelines
src/utils/            Shared split and metrics, coordinates, file helpers
tests/                Offline test suite
```

## Troubleshooting

- **"Setup required" in the dashboard:** a file is missing from `models/`. Restore it from git, or retrain with the steps above.
- **"Feature mismatch":** the model and preprocessor come from different training runs. Retrain, then run `python scripts/verify_match.py`.
- **`No module named 'api'`:** start the API with `python -m uvicorn`, from the project folder.

## Data sources

| Data | Source | Licence |
|---|---|---|
| Crop area and production | [Crop Production in India, Kaggle](https://www.kaggle.com/datasets/abhinand05/crop-production-in-india) | CC0 |
| Past weather | [NASA POWER](https://power.larc.nasa.gov/) | Public domain |
| Seasonal forecast | [Weather data by Open-Meteo.com](https://open-meteo.com/) | CC BY 4.0 |
| Irrigation coverage | Agriculture Census 2015-16 | Government of India |
| NPK use | Department of Fertilizers | Government of India |

## Roadmap

- Train on seasonal weather so that forecast mode is reliable
- District-level weather, irrigation and soil data
- Satellite vegetation data (NDVI)
- Hindi and Bengali in the dashboard

## Licence and author

Released under the [MIT License](LICENSE). Built by [Nilay Naha](https://github.com/AmiNilay).
