# Crop Yield Prediction System

Estimates the yield of 15 crops across 33 Indian states and union territories, in quintals per hectare. It has a Streamlit dashboard, a REST API and a project website, and it explains each prediction with SHAP.

[Open the dashboard](https://crop-yield-predictor-system.streamlit.app) · [Report a problem](https://github.com/AmiNilay/Crop-Yield-Prediction-System/issues)

![Dashboard showing a rice prediction for Punjab](docs/screenshots/tab1_prediction.jpg)

## What it does

You choose a crop, state, season and year. The app adds the typical district crop area, growing-season weather, irrigation and fertiliser figures for that state, and an XGBoost model returns a yield estimate.

- **Dashboard:** prediction, SHAP explanation, data charts and model accuracy, in four tabs.
- **API:** 14 endpoints for predictions, weather, forecasts, risk and reference data.
- **Website:** a quick estimator in English, Hindi and Bengali, in [docs/](docs/).

## Accuracy

Measured on 42,827 records held out from training (20%, stratified by crop).

| Metric | Model | Simple average* |
|---|---|---|
| R² | 0.930 | 0.888 |
| RMSE (q/ha) | 12.41 | 15.64 |
| MAE (q/ha) | 5.35 | 6.76 |
| MAPE | 34.2% | 36.4% |

\* The average training yield for the same crop, state and season.

The high overall R² comes mostly from telling crops apart: potatoes yield far more than pulses. Within one crop, the model explains less:

| Crop | Test records | Average yield (q/ha) | MAE (q/ha) | R² |
|---|---|---|---|---|
| Potato | 2,413 | 133.5 | 24.0 | 0.82 |
| Onion | 2,426 | 125.7 | 20.2 | 0.81 |
| Wheat | 2,548 | 23.1 | 4.3 | 0.77 |
| Dry chillies | 1,934 | 15.6 | 4.6 | 0.76 |
| Maize | 4,751 | 24.6 | 5.9 | 0.72 |
| Rice | 4,955 | 21.7 | 4.2 | 0.67 |
| Rapeseed and mustard | 2,475 | 8.6 | 2.1 | 0.65 |
| Sunflower | 1,619 | 9.8 | 2.4 | 0.63 |
| Groundnut | 2,904 | 13.8 | 3.5 | 0.55 |
| Moong | 3,465 | 5.3 | 1.5 | 0.49 |
| Urad | 3,369 | 5.8 | 1.5 | 0.48 |
| Sesamum | 2,937 | 4.3 | 1.4 | 0.45 |
| Gram | 2,344 | 9.4 | 2.2 | 0.44 |
| Jowar | 2,207 | 11.3 | 3.6 | 0.34 |
| Arhar (tur) | 2,480 | 8.7 | 2.9 | 0.15 |

Predicting years it has not seen is harder. A model trained on 1997–2018 and tested on 2019–2022 scored an R² of 0.901, against 0.881 for the simple average.

### Limits

- **State level, not field level.** Weather, irrigation and fertiliser are state averages.
- **Records end with crop year 2022–23.** Later varieties and practices are not reflected.
- **Overrides are not advice.** You can enter your own irrigation and NPK values, but the model only saw one value per state. It cannot tell you what more water or fertiliser would add.
- **Weather moves the estimate only a little.** In testing, the model scored about the same with or without weather data. Expect a forecast to shift most estimates by less than 10%.
- **Seasonal forecasts are uncertain.** They lose most of their skill after the first few weeks. The dashboard shows how much of a season is observed, forecast or assumed normal.
- **Four territories use default irrigation and NPK values.** These are Andaman and Nicobar Islands, Chandigarh, Dadra and Nagar Haveli, and Puducherry.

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

To rebuild the training data, download the [source file](https://ckandev.indiadataportal.com/dataset/area-production-yield-apy) ("Crop Wise Area Production Yield") and run `python scripts/clean_crop_data.py path/to/file.csv`.

Then run these in order. The last four steps keep the schema, metrics and website in step with the new model.

```bash
python -m src.pipeline.train_pipeline
python scripts/rebuild_schema.py
python scripts/verify_match.py
python scripts/compute_metrics.py
python scripts/build_site_data.py
```

## API

Open `/docs` on a running API for Swagger, an interactive page where you can send requests from the browser.

To host it free on Render, open [this setup link](https://render.com/deploy?repo=https://github.com/AmiNilay/Crop-Yield-Prediction-System), sign in with GitHub and press **Apply**. The settings are in [render.yaml](render.yaml), and `requirements-api.txt` lists only what the API needs. A free service sleeps when idle, so the first request after a break is slow.

```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -H "Content-Type: application/json" \
  -d '{"crop": "Rice", "state": "Punjab", "season": "Kharif", "crop_year": 2022, "area": 5}'
```

Response (shortened):

```json
{
  "predicted_yield": 41.0337,
  "crop": "RICE",
  "state": "Punjab",
  "season": "KHARIF",
  "area": 5.0,
  "total_harvest": 205.17,
  "district_area": 117000.0,
  "weather_source": "historical",
  "season_period": "Jun 2022 to Oct 2022",
  "irrigation_pct": 94.0,
  "irrigation_source": "state-avg",
  "npk_consumption": 248.0,
  "npk_source": "state-avg",
  "unit": "Quintal/Hectare"
}
```

`area` is the farm area in hectares and only affects `total_harvest`. The yield itself is estimated for the typical district area (`district_area`), because the model learned from whole districts and underestimates yields for farm-sized areas.

Optional fields are `irrigation_pct` (0–100) and `npk_kg_per_ha` (0–500). Add `?forecast=true` to use forecast weather for the current or next run of the season; `crop_year` is then ignored. Names are not case-sensitive. An unknown name returns 422, and unavailable weather (including a season too far ahead to forecast) returns 503.

| Method | Endpoint | Returns |
|---|---|---|
| POST | `/api/v1/predict` | Yield estimate |
| GET | `/api/v1/health` | Whether the model is loaded |
| GET | `/api/v1/model/info` | Model metadata |
| GET | `/api/v1/model/metrics` | Accuracy, overall and per crop |
| GET | `/api/v1/crops`, `/states`, `/seasons` | Supported values |
| GET | `/api/v1/weather?state=X&year=Y&season=Z` | Weather for a season, a year, or the last 365 days |
| GET | `/api/v1/forecast?state=X&season=Y` | Seasonal forecast |
| GET | `/api/v1/irrigation?state=X` | Irrigation coverage |
| GET | `/api/v1/fertilizer?state=X`, `/fertilizer/all` | NPK use |
| GET | `/api/v1/risk?state=X`, `/risk/all` | Weather risk alerts |

## How it works

1. **Data.** 214,134 district records covering crop years 1997–2022. Cleaning removes "Total" rows, missing harvests and yields more than five times above or below the usual figure for the same crop, state and season. Production is dropped, because yield is calculated from it.
2. **Features.** Crop, state, season, year and district crop area, plus four weather values, irrigation and NPK. Encoding turns these 11 inputs into 59 features.
3. **Model.** XGBoost regression, tuned with a 16-combination grid search and 3-fold cross-validation.
4. **Explanation.** SHAP shows how much each feature moved a prediction.

### Weather

The model is trained on weather for the months each crop grows, not the calendar year:

| Season | Months used for crop year 2014 |
|---|---|
| Autumn | May to Sep 2014 |
| Kharif | Jun to Oct 2014 |
| Winter | Jul to Dec 2014 |
| Rabi | Nov 2014 to Mar 2015 |
| Summer | Feb to May 2015 |
| Whole year | Jun 2014 to May 2015 |

Autumn and winter crops are mostly rice, named for when it is harvested.

Forecast mode builds the same figures for the current or next season. It uses NASA POWER observations for days already past. For the next seven months it takes Open-Meteo's forecast of how far each month will differ from normal and adds that to the NASA normal, because raw forecast values are not bias-corrected. Later months are assumed normal. Results are kept within the range recorded since 1997.

```
api/                  FastAPI service
dashboard/            Streamlit app
data/raw/             Crop, irrigation and fertiliser data
data/weather_monthly.json   Monthly NASA POWER weather for every state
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
| Crop area and production | Directorate of Economics and Statistics, Ministry of Agriculture, via [India Data Portal](https://ckandev.indiadataportal.com/dataset/area-production-yield-apy) | ODC Attribution |
| Past weather | [NASA POWER](https://power.larc.nasa.gov/) | Public domain |
| Seasonal forecast | [Weather data by Open-Meteo.com](https://open-meteo.com/) | CC BY 4.0 |
| Irrigation coverage | Agriculture Census 2015-16 | Government of India |
| NPK use | Department of Fertilizers | Government of India |

## Roadmap

- District-level weather, irrigation and soil data
- Satellite vegetation data (NDVI)
- Hindi and Bengali in the dashboard

## Licence and author

Released under the [MIT License](LICENSE). Built by [Nilay Naha](https://github.com/AmiNilay).
