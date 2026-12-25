"""
api/main.py

FastAPI serving layer — v3.2 with forecast mode + farmer overrides.

Endpoints:
    GET  /                                  → Redirect to /docs
    GET  /api/v1/health                     → System health check
    GET  /api/v1/model/info                 → Model metadata
    GET  /api/v1/model/metrics              → Evaluation metrics
    GET  /api/v1/crops                      → List supported crops
    GET  /api/v1/states                     → List supported states
    GET  /api/v1/seasons                    → List supported seasons
    GET  /api/v1/weather?state=X&year=Y&season=Z → Past weather (NASA POWER)
    GET  /api/v1/forecast?state=X&season=Y  → Seasonal forecast (Open-Meteo)
    GET  /api/v1/irrigation?state=X         → Irrigation coverage
    GET  /api/v1/fertilizer?state=X         → NPK consumption
    GET  /api/v1/fertilizer/all             → All states NPK
    GET  /api/v1/risk?state=X               → Weather risk for state
    GET  /api/v1/risk/all                   → Weather risk all states
    POST /api/v1/predict?forecast=true|false → Yield prediction
"""

import json
import logging
import os
import sys
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

HAS_XGB: bool = False
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    pass

from src.components.fertilizer_data import (
    FERTILIZER_FEATURE,
    get_all_fertilizer,
    get_fertilizer_for_state,
)
from src.components.irrigation_data import (
    IRRIGATION_FEATURE,
    get_all_irrigation,
    get_irrigation_for_state,
)
from src.components.weather_data import (
    PERIOD_LABEL,
    get_weather_for_state,
    is_complete_weather,
)
from src.components.season_weather import (
    WEATHER_FEATURES,
    get_season_normal,
    get_season_weather,
    season_label,
    season_months,
)
from src.components.forecast_data import (
    FORECAST_FEATURES,
    get_forecast_for_state,
)
from src.components.weather_risk import (
    RiskAlert,
    RiskAssessment,
    assess_all_states,
    assess_state_risk,
)
from src.utils.geo_coords import get_coordinates
from src.utils.typical_area import typical_area

MODELS_DIR: Path = PROJECT_ROOT / "models"
SCHEMA_PATH: Path = MODELS_DIR / "feature_schema.json"
METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("api")

API_TO_COLUMN: Dict[str, str] = {
    "crop": "crop",
    "state": "state",
    "season": "season",
    "crop_year": "crop_year",
}


# ---------------------------------------------------------------------------
#  Pydantic models
# ---------------------------------------------------------------------------

class PredictionRequest(BaseModel):
    # Swagger fills "Try it out" with this. Without it, the optional overrides
    # would be sent as made-up numbers.
    model_config = ConfigDict(json_schema_extra={"example": {
        "crop": "Rice", "state": "Punjab", "season": "Kharif",
        "crop_year": 2022, "area": 5,
    }})

    crop: str = Field(..., examples=["RICE"])
    state: str = Field(..., examples=["Punjab"])
    season: str = Field(..., examples=["KHARIF"])
    crop_year: int = Field(
        2022, ge=1997, le=2022, examples=[2018],
        description=(
            "Year the season starts in (SUMMER falls in the next calendar "
            "year). Ignored with forecast=true, which uses the latest "
            "training year."
        ),
    )
    area: float = Field(
        1.0, ge=0.1, le=10000,
        description=(
            "Farm area in hectares. Used for total_harvest only; it does not "
            "change the yield per hectare."
        ),
    )
    irrigation_pct: Optional[float] = Field(
        None, ge=0, le=100,
        description="Irrigation coverage %. None = use state average.",
    )
    npk_kg_per_ha: Optional[float] = Field(
        None, ge=0, le=500,
        description="NPK consumption kg/ha. None = use state average.",
    )


class PredictionResponse(BaseModel):
    predicted_yield: float
    crop: str
    state: str
    season: str
    crop_year: int
    area: float
    total_harvest: float = Field(description="Quintals from the farm area")
    district_area: float = Field(
        description="Typical district area in hectares, used for the estimate"
    )
    weather_source: str
    season_period: Optional[str] = None
    weather: Optional[Dict[str, float]] = None
    irrigation_pct: float
    irrigation_source: str
    npk_consumption: float
    npk_source: str
    forecast_confidence: Optional[str] = None
    forecast_spread: Optional[Dict[str, float]] = None
    forecast_warning: Optional[str] = None
    normal_yield: Optional[float] = Field(
        None, description="Forecast mode: estimate if the weather were normal"
    )
    yield_delta: Optional[float] = None
    model_version: str = "5.0.0"
    unit: str = "Quintal/Hectare"


class HealthResponse(BaseModel):
    status: str = "healthy"
    model_loaded: bool
    preprocessor_loaded: bool
    schema_loaded: bool
    weather_cache_loaded: bool


class WeatherResponse(BaseModel):
    state: str
    latitude: float
    longitude: float
    period: str
    weather: Dict[str, float]
    source: str


class AlertModel(BaseModel):
    level: str
    category: str
    icon: str
    title: str
    message: str
    metric_name: str
    current_value: float
    threshold: float
    norm_value: float
    deviation_pct: float


class RiskResponse(BaseModel):
    state: str
    overall_risk: str
    overall_icon: str
    alerts: List[AlertModel]
    weather: Dict[str, float]
    summary: str


class RiskAllResponse(BaseModel):
    period: str
    states_assessed: int
    assessments: List[RiskResponse]


class IrrigationResponse(BaseModel):
    state: str
    irrigation_coverage_pct: float
    category: str
    description: str


class FertilizerResponse(BaseModel):
    state: str
    npk_consumption_kg_per_ha: float
    category: str
    description: str


class ForecastResponse(BaseModel):
    state: str
    season: str
    weather: Dict[str, float]
    forecast_spread: Dict[str, float]
    forecast_confidence: str
    season_period: str
    coverage_pct: float = Field(description="Share of the season that is forecast")
    observed_pct: float = Field(description="Share already observed")
    normal_pct: float = Field(description="Share assumed to be normal weather")
    forecast_horizon_days: int
    historical_baseline: Optional[Dict[str, float]] = None
    historical_delta: Optional[Dict[str, float]] = None
    historical_delta_pct: Optional[Dict[str, float]] = None
    warning: Optional[str] = None
    source: str
    attribution: str


# ---------------------------------------------------------------------------
#  Application state
# ---------------------------------------------------------------------------

class ModelState:
    def __init__(self) -> None:
        self.booster: Optional[Any] = None
        self.preprocessor: Optional[Any] = None
        self.schema: Optional[Dict[str, Any]] = None
        self.metadata: Optional[Dict[str, Any]] = None
        self.output_feature_names: List[str] = []
        self.feature_columns: List[str] = []
        self.weather_cache_loaded: bool = False

    def is_ready(self) -> bool:
        return self.booster is not None and self.preprocessor is not None


state = ModelState()


def _load_artifacts() -> None:
    if SCHEMA_PATH.exists():
        with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
            state.schema = json.load(f)
        state.feature_columns = state.schema.get("feature_columns", [])
        state.output_feature_names = state.schema.get("output_feature_names", [])
        logger.info("Loaded feature_schema.json (%d features)", len(state.feature_columns))

    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            state.metadata = json.load(f)
        logger.info("Loaded model_metadata.json (v%s)", state.metadata.get("model_version"))

    pp_path = MODELS_DIR / "preprocessor.pkl"
    if pp_path.exists():
        try:
            state.preprocessor = joblib.load(str(pp_path))
            logger.info("Loaded preprocessor.pkl via joblib")
        except Exception:
            try:
                import pickle
                with open(pp_path, "rb") as f:
                    state.preprocessor = pickle.load(f)
                logger.info("Loaded preprocessor.pkl via pickle")
            except Exception as exc:
                logger.error("Cannot load preprocessor.pkl: %s", exc)

    if HAS_XGB:
        for fname in ("model.json", "model.ubj"):
            path = MODELS_DIR / fname
            if path.exists():
                try:
                    booster = xgb.Booster()
                    booster.load_model(str(path))
                    state.booster = booster
                    logger.info("Loaded %s", fname)
                    break
                except Exception:
                    continue

    if state.booster is None:
        pkl_path = MODELS_DIR / "model.pkl"
        if pkl_path.exists():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = joblib.load(str(pkl_path))
                if hasattr(model, "get_booster"):
                    state.booster = model.get_booster()
                    logger.info("Loaded model.pkl (extracted Booster)")
            except Exception as exc:
                logger.error("Cannot load model.pkl: %s", exc)

    from src.components.weather_data import CACHE_PATH
    state.weather_cache_loaded = CACHE_PATH.exists()
    if state.weather_cache_loaded:
        logger.info("Weather cache found: %s", CACHE_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading model artifacts...")
    _load_artifacts()
    if state.is_ready():
        logger.info("Model ready.")
    else:
        logger.warning("Model NOT ready.")
    yield
    logger.info("Shutting down.")


# ---------------------------------------------------------------------------
#  App creation
# ---------------------------------------------------------------------------

# Shown in this order in Swagger.
OPENAPI_TAGS = [
    {"name": "Prediction", "description": "Estimate a yield from past or forecast weather."},
    {"name": "System", "description": "Whether the service is running."},
    {"name": "Model", "description": "Model details and accuracy."},
    {"name": "Reference", "description": "Valid names to use in requests."},
    {"name": "Weather", "description": "Past weather for a state."},
    {"name": "Forecast", "description": "Seasonal weather forecast."},
    {"name": "Inputs", "description": "Irrigation and fertiliser figures for each state."},
    {"name": "Risk Alerts", "description": "Weather risk compared with fixed limits."},
]

app = FastAPI(
    title="Crop Yield Prediction API",
    description=(
        "Estimates crop yield in quintals per hectare for 15 crops in 33 Indian "
        "states and union territories.\n\n"
        "**Try it:** open `POST /api/v1/predict` below, press **Try it out**, "
        "then **Execute**. No key is needed.\n\n"
        "Estimates are for a typical district, not a single field. Weather: NASA "
        "POWER. Forecasts: [Weather data by Open-Meteo.com](https://open-meteo.com/) "
        "(CC BY 4.0).\n\n"
        "[Dashboard](https://crop-yield-predictor-system.streamlit.app) \u00b7 "
        "[Source code](https://github.com/AmiNilay/Crop-Yield-Prediction-System)"
    ),
    openapi_tags=OPENAPI_TAGS,
    license_info={"name": "MIT", "identifier": "MIT"},
    swagger_ui_parameters={"defaultModelsExpandDepth": -1},
    version="5.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
#  Root redirect
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
async def root():
    """Redirect root to Swagger UI."""
    return RedirectResponse(url="/docs")


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

def _assessment_to_response(a: RiskAssessment) -> RiskResponse:
    return RiskResponse(
        state=a.state,
        overall_risk=a.overall_risk,
        overall_icon=a.overall_icon,
        alerts=[
            AlertModel(
                level=al.level,
                category=al.category,
                icon=al.icon,
                title=al.title,
                message=al.message,
                metric_name=al.metric_name,
                current_value=al.current_value,
                threshold=al.threshold,
                norm_value=al.norm_value,
                deviation_pct=al.deviation_pct,
            )
            for al in a.alerts
        ],
        weather=a.weather,
        summary=a.summary,
    )


def _canonical_value(field: str, value: str) -> str:
    """Return the schema's spelling of a value, ignoring case and outer spaces.

    The encoder silently treats an unrecognised spelling as the baseline
    category, so the model must only ever see the exact schema value.
    """
    options = (state.schema or {}).get(f"unique_{field}", [])
    if not options:
        return value
    wanted = value.strip().casefold()
    for option in options:
        if option.casefold() == wanted:
            return option
    raise HTTPException(status_code=422, detail=f"Unknown {field} '{value}'.")


def _irrigation_category(pct: float) -> tuple:
    if pct >= 80:
        return "Very High", "Predominantly irrigated."
    elif pct >= 60:
        return "High", "Significant irrigation."
    elif pct >= 40:
        return "Moderate", "Partial irrigation."
    elif pct >= 20:
        return "Low", "Mostly rain-fed."
    return "Very Low", "Predominantly rain-fed."


def _fertilizer_category(kg_ha: float) -> tuple:
    if kg_ha >= 200:
        return "Very High", "Intensive chemical inputs."
    elif kg_ha >= 150:
        return "High", "Above-average use."
    elif kg_ha >= 100:
        return "Moderate", "Average consumption."
    elif kg_ha >= 50:
        return "Low", "Below-average use."
    return "Very Low", "Minimal inputs."


# ---------------------------------------------------------------------------
#  System endpoints
# ---------------------------------------------------------------------------

@app.get("/api/v1/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    return HealthResponse(
        status="healthy" if state.is_ready() else "degraded",
        model_loaded=state.booster is not None,
        preprocessor_loaded=state.preprocessor is not None,
        schema_loaded=state.schema is not None,
        weather_cache_loaded=state.weather_cache_loaded,
    )


# ---------------------------------------------------------------------------
#  Model endpoints
# ---------------------------------------------------------------------------

@app.get("/api/v1/model/info", tags=["Model"])
async def model_info() -> Dict[str, Any]:
    if state.metadata:
        return state.metadata
    return {"message": "No model_metadata.json found."}


@app.get("/api/v1/model/metrics", tags=["Model"])
async def model_metrics() -> Dict[str, Any]:
    if state.metadata and "evaluation" in state.metadata:
        return state.metadata["evaluation"]
    raise HTTPException(status_code=404, detail="Metrics not available.")


# ---------------------------------------------------------------------------
#  Reference endpoints
# ---------------------------------------------------------------------------

@app.get("/api/v1/crops", tags=["Reference"])
async def list_crops() -> Dict[str, List[str]]:
    if not state.schema:
        raise HTTPException(status_code=503, detail="Schema not loaded.")
    return {"crops": state.schema.get("unique_crop", [])}


@app.get("/api/v1/states", tags=["Reference"])
async def list_states() -> Dict[str, List[str]]:
    if not state.schema:
        raise HTTPException(status_code=503, detail="Schema not loaded.")
    return {"states": state.schema.get("unique_state", [])}


@app.get("/api/v1/seasons", tags=["Reference"])
async def list_seasons() -> Dict[str, List[str]]:
    if not state.schema:
        raise HTTPException(status_code=503, detail="Schema not loaded.")
    return {"seasons": state.schema.get("unique_season", [])}


# ---------------------------------------------------------------------------
#  Weather & Forecast endpoints
# ---------------------------------------------------------------------------

@app.get("/api/v1/weather", response_model=WeatherResponse, tags=["Weather"])
async def get_weather(
    state_name: str = Query(..., alias="state"),
    year: Optional[int] = Query(None),
    season: Optional[str] = Query(
        None, description="With year: weather for that growing season"
    ),
) -> WeatherResponse:
    """Get past weather from NASA POWER.

    Rain is a total for the period: the season, the calendar year or the last
    365 days.
    """
    if season and not year:
        raise HTTPException(status_code=422, detail="Give a year with season.")
    lat, lon = get_coordinates(state_name)
    try:
        if season:
            months = season_months(season, year)
            weather = get_season_weather(state_name, season, year)
            period = season_label(months)
        elif year:
            weather = get_weather_for_state(state_name, year=year)
            period = f"Year {year}"
        else:
            weather = get_weather_for_state(state_name)
            period = PERIOD_LABEL
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return WeatherResponse(
        state=state_name,
        latitude=lat,
        longitude=lon,
        period=period,
        weather=weather,
        source="NASA POWER",
    )


@app.get("/api/v1/forecast", response_model=ForecastResponse, tags=["Forecast"])
async def get_forecast(
    state_name: str = Query(..., alias="state"),
    season: str = Query(
        ..., description="KHARIF, RABI, SUMMER, AUTUMN, WINTER, WHOLE YEAR"
    ),
) -> ForecastResponse:
    """Get the forecast for the current or next run of a season.

    Combines observed days, forecast anomalies and normal weather.
    forecast_spread is the usual year-to-year variation, not forecast error.

    Data source: Open-Meteo Seasonal Forecast API (CC-BY 4.0).
    """
    try:
        fc = get_forecast_for_state(
            _canonical_value("state", state_name), _canonical_value("season", season)
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"No forecast available: {exc}")

    weather = {k: fc[k] for k in FORECAST_FEATURES if k in fc}

    return ForecastResponse(
        state=state_name,
        season=season.upper(),
        weather=weather,
        forecast_spread=fc.get("forecast_spread", {}),
        forecast_confidence=fc.get("forecast_confidence", "unknown"),
        season_period=fc["season_period"],
        coverage_pct=fc["coverage_pct"],
        observed_pct=fc["observed_pct"],
        normal_pct=fc["normal_pct"],
        forecast_horizon_days=fc.get("forecast_horizon_days", 0),
        historical_baseline=fc.get("historical_baseline"),
        historical_delta=fc.get("historical_delta"),
        historical_delta_pct=fc.get("historical_delta_pct"),
        warning=fc.get("warning"),
        source=fc.get("source", "Open-Meteo Seasonal Forecast"),
        attribution="Weather data by Open-Meteo.com",
    )


# ---------------------------------------------------------------------------
#  Agricultural input endpoints
# ---------------------------------------------------------------------------

@app.get("/api/v1/irrigation", response_model=IrrigationResponse, tags=["Inputs"])
async def get_irrigation(
    state_name: str = Query(..., alias="state"),
) -> IrrigationResponse:
    """Get irrigation coverage percentage for a state."""
    pct = get_irrigation_for_state(state_name)
    cat, desc = _irrigation_category(pct)
    return IrrigationResponse(
        state=state_name,
        irrigation_coverage_pct=pct,
        category=cat,
        description=desc,
    )


@app.get("/api/v1/fertilizer", response_model=FertilizerResponse, tags=["Inputs"])
async def get_fertilizer(
    state_name: str = Query(..., alias="state"),
) -> FertilizerResponse:
    """Get NPK fertilizer consumption for a state."""
    kg_ha = get_fertilizer_for_state(state_name)
    cat, desc = _fertilizer_category(kg_ha)
    return FertilizerResponse(
        state=state_name,
        npk_consumption_kg_per_ha=kg_ha,
        category=cat,
        description=desc,
    )


@app.get("/api/v1/fertilizer/all", tags=["Inputs"])
async def get_fertilizer_all() -> Dict[str, Any]:
    """Get NPK fertilizer consumption for all states."""
    data = get_all_fertilizer()
    result = {}
    for sn, kg_ha in sorted(data.items()):
        cat, _ = _fertilizer_category(kg_ha)
        result[sn] = {"npk_consumption_kg_per_ha": kg_ha, "category": cat}
    return {"states": result}


# ---------------------------------------------------------------------------
#  Risk assessment endpoints
# ---------------------------------------------------------------------------

@app.get("/api/v1/risk", response_model=RiskResponse, tags=["Risk Alerts"])
async def get_risk(
    state_name: str = Query(..., alias="state"),
) -> RiskResponse:
    """Get weather risk assessment for a state."""
    try:
        return _assessment_to_response(assess_state_risk(state_name))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/v1/risk/all", response_model=RiskAllResponse, tags=["Risk Alerts"])
async def get_risk_all() -> RiskAllResponse:
    """Get weather risk assessment for all states."""
    try:
        assessments = assess_all_states()
        return RiskAllResponse(
            period=PERIOD_LABEL,
            states_assessed=len(assessments),
            assessments=[_assessment_to_response(a) for a in assessments],
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
#  Prediction endpoint
# ---------------------------------------------------------------------------

@app.post("/api/v1/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_yield(
    request: PredictionRequest,
    forecast: bool = Query(
        False,
        description="Use Open-Meteo forecast instead of historical weather",
    ),
) -> PredictionResponse:
    """Predict crop yield.

    Set ?forecast=true to use seasonal forecast weather.
    Optionally supply irrigation_pct and npk_kg_per_ha to override
    state averages with farmer-specific values.
    """
    if not state.is_ready():
        raise HTTPException(status_code=503, detail="Model not loaded.")

    # Validate inputs and convert them to the spelling the model was trained on
    request.crop = _canonical_value("crop", request.crop)
    request.state = _canonical_value("state", request.state)
    request.season = _canonical_value("season", request.season)

    # Weather routing. Without real weather there is no prediction: the
    # preprocessor would otherwise fill in medians and hide the failure.
    weather_source = "forecast" if forecast else "historical"
    forecast_confidence = None
    forecast_spread = None
    forecast_warning = None
    season_period = None
    normal_yield = None
    yield_delta = None

    try:
        if forecast:
            fc = get_forecast_for_state(request.state, request.season)
            weather = {k: fc[k] for k in WEATHER_FEATURES if k in fc}
            forecast_confidence = fc.get("forecast_confidence")
            forecast_spread = fc.get("forecast_spread")
            forecast_warning = fc.get("warning")
            season_period = fc.get("season_period")
            # The model cannot extrapolate its year trend past the training data.
            years = (state.schema or {}).get("unique_crop_year")
            request.crop_year = int(max(years)) if years else 2022
        else:
            weather = get_season_weather(
                request.state, request.season, request.crop_year
            )
            season_period = season_label(
                season_months(request.season, request.crop_year)
            )
        if not is_complete_weather(weather):
            raise ValueError("weather data is incomplete")
    except Exception as exc:
        logger.error("No %s weather for %s: %s", weather_source, request.state, exc)
        raise HTTPException(
            status_code=503,
            detail=(
                f"No {weather_source} weather available for {request.state}, "
                f"so no prediction was made: {exc}"
            ),
        )

    # Irrigation: user override or state average
    if request.irrigation_pct is not None:
        irrigation_val = request.irrigation_pct
        irrigation_source = "user"
        logger.info(
            "API: Using farmer irrigation override: %.1f%%", irrigation_val
        )
    else:
        irrigation_val = get_irrigation_for_state(request.state)
        irrigation_source = "state-avg"
        logger.info(
            "API: Using state-average irrigation: %.1f%%", irrigation_val
        )

    # NPK: user override or state average
    if request.npk_kg_per_ha is not None:
        npk_val = request.npk_kg_per_ha
        npk_source = "user"
        logger.info("API: Using farmer NPK override: %.1f kg/ha", npk_val)
    else:
        npk_val = get_fertilizer_for_state(request.state)
        npk_source = "state-avg"
        logger.info("API: Using state-average NPK: %.1f kg/ha", npk_val)

    # Build input row
    row: Dict[str, Any] = {}
    for api_key, col_name in API_TO_COLUMN.items():
        row[col_name] = getattr(request, api_key, None)
    row["area"] = typical_area(request.crop, request.state, request.season)
    for feat in WEATHER_FEATURES:
        row[feat] = weather[feat]
    row[IRRIGATION_FEATURE] = irrigation_val
    row[FERTILIZER_FEATURE] = npk_val

    input_df = pd.DataFrame([row], columns=state.feature_columns)

    try:
        X_t = state.preprocessor.transform(input_df)
        if hasattr(X_t, "toarray"):
            X_t = X_t.toarray()
        X_arr = np.asarray(X_t, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        dmat = xgb.DMatrix(
            X_arr, feature_names=state.output_feature_names or None
        )
        prediction = max(0.0, float(state.booster.predict(dmat)[0]))

        # In forecast mode, also estimate the yield under normal weather
        if forecast:
            try:
                hist_weather = get_season_normal(request.state, request.season)
                hist_row = dict(row)
                for feat in WEATHER_FEATURES:
                    hist_row[feat] = hist_weather.get(feat)
                hist_df = pd.DataFrame(
                    [hist_row], columns=state.feature_columns
                )
                hist_X = state.preprocessor.transform(hist_df)
                if hasattr(hist_X, "toarray"):
                    hist_X = hist_X.toarray()
                hist_arr = np.asarray(hist_X, dtype=np.float32)
                hist_dmat = xgb.DMatrix(
                    hist_arr,
                    feature_names=state.output_feature_names or None,
                )
                normal_yield = max(
                    0.0, float(state.booster.predict(hist_dmat)[0])
                )
                yield_delta = round(prediction - normal_yield, 4)
            except Exception:
                pass

        version = "5.0.0"
        if state.metadata:
            version = state.metadata.get("model_version", version)

        return PredictionResponse(
            predicted_yield=round(prediction, 4),
            crop=request.crop,
            state=request.state,
            season=request.season,
            crop_year=request.crop_year,
            area=request.area,
            total_harvest=round(prediction * request.area, 2),
            district_area=row["area"],
            weather_source=weather_source,
            season_period=season_period,
            weather=weather,
            irrigation_pct=round(irrigation_val, 1),
            irrigation_source=irrigation_source,
            npk_consumption=round(npk_val, 1),
            npk_source=npk_source,
            forecast_confidence=forecast_confidence,
            forecast_spread=forecast_spread,
            forecast_warning=forecast_warning,
            normal_yield=(
                round(normal_yield, 4) if normal_yield is not None else None
            ),
            yield_delta=yield_delta,
            model_version=version,
        )
    except Exception as exc:
        logger.error("Prediction failed: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"Prediction failed: {exc}"
        )