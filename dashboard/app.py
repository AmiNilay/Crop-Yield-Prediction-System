"""
dashboard/app.py

AI-Powered Crop Yield Prediction System — Streamlit Dashboard
Version 3.2.3 — Debug logging for cloud deployment

Fixes:
  v3.2.1: Checkbox, button placement, badge dedup, icon consistency
  v3.2.2: Dataset loading cloud-safe (graceful None return)
  v3.2.3: Debug logging in predict_yield for cloud error diagnosis
"""

# =========================================================================
#  SECTION 1 — Imports & Environment
# =========================================================================

import base64
import json as json_lib
import os
import pickle
import re
import sys
import tempfile
import traceback
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# An update can replace files while this process keeps running. Drop modules and
# cached models loaded from the previous version, so versions are never mixed.
_loaded = sys.modules.get("src")
if _loaded is not None and (
    not hasattr(_loaded, "source_version")
    or _loaded.LOADED_VERSION != _loaded.source_version()
):
    print("[INFO] Files changed since startup: reloading code, model and data")
    for _name in [n for n in sys.modules if n == "src" or n.startswith("src.")]:
        sys.modules.pop(_name, None)
    st.cache_data.clear()
    st.cache_resource.clear()

from src.components.weather_data import (
    get_weather_for_state,
    is_complete_weather,
)
from src.components.season_weather import (
    WEATHER_FEATURES,
    add_season_weather,
    get_season_normal,
    get_season_weather,
    season_label,
    season_months,
)
from src.components.forecast_data import get_forecast_for_state
from src.components.weather_risk import (
    assess_all_states,
    assess_state_risk,
)
from src.components.irrigation_data import (
    IRRIGATION_FEATURE,
    get_irrigation_for_state,
    enrich_dataframe_with_irrigation,
)
from src.components.fertilizer_data import (
    FERTILIZER_FEATURE,
    get_fertilizer_for_state,
    enrich_dataframe_with_fertilizer,
)
from src.utils.evaluation import (
    per_crop_metrics,
    regression_metrics,
    split_train_test,
)
from src.utils.geo_coords import get_coordinates
from src.utils.typical_area import typical_area

HAS_XGB: bool
try:
    import xgboost as xgb

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

HAS_SHAP: bool
try:
    import shap

    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

MODELS_DIR: Path = PROJECT_ROOT / "models"
DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
DATA_PROC_DIR: Path = PROJECT_ROOT / "data" / "processed"
SCHEMA_PATH: Path = MODELS_DIR / "feature_schema.json"


# =========================================================================
#  SECTION 2 — Page Configuration & Styles
# =========================================================================

st.set_page_config(
    page_title="Crop Yield Predictor",
    page_icon="\U0001f33e",
    layout="wide",
    initial_sidebar_state="expanded",
)

SCENE_URI: str = "data:image/svg+xml;base64," + base64.b64encode(
    (PROJECT_ROOT / "dashboard" / "scene.svg").read_bytes()
).decode("ascii")

st.markdown(
    """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Anek+Latin:wdth,wght@75..125,400..800&display=swap" rel="stylesheet">
<style>
    .stApp { background: #fdfdf8; color: #14301f; }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] { padding-top: 3.5rem; max-width: 80rem; }
    section[data-testid="stSidebar"] { background: #e9f2e0; }
    section[data-testid="stSidebar"] hr { margin: 0.4rem 0; }
    [data-testid="stSidebar"] [data-baseweb="select"] > div,
    [data-testid="stSidebar"] [data-baseweb="select"] > div > div,
    [data-testid="stSidebar"] [data-testid="stNumberInputContainer"],
    [data-testid="stSidebar"] input { background: #fff; }
    h1,h2,h3,h4,h5,h6 {
        font-family: 'Anek Latin', sans-serif !important;
        color: #14301f !important;
        font-weight: 700 !important;
    }
    p,li,label,small,.stMarkdown,.stCaption,.stAlert,button,input {
        font-family: 'Anek Latin', sans-serif;
    }
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: #466052; opacity: 1; }
    [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) { background: #e9f2e0; color: #174a30; }
    hr { border-color: #d3dfcf !important; }

    .hero {
        position: relative;
        overflow: hidden;
        min-height: 17rem;
        display: flex;
        align-items: center;
        padding: 1.5rem;
        border-radius: 22px;
        background: SCENE center bottom / cover no-repeat,
            linear-gradient(#a5d8ea, #f6f4d4 70%);
        margin-bottom: 0.5rem;
    }
    .hero > div { background: #fff; border-radius: 16px; padding: 1.5rem 1.8rem; max-width: 24rem; box-shadow: 0 18px 36px -16px rgba(20,48,31,0.5); }
    .hero h1 { font-size: 2.3rem; line-height: 1.05; padding: 0; margin: 0; }
    .hero p { color: #14301f; font-size: 1.05rem; line-height: 1.45; margin: 0.7rem 0 0; }

    [data-testid="stMetric"] { background: #eff5e8; border-radius: 14px; padding: 1rem 1.2rem; height: 100%; }
    [data-testid="stMetricValue"] {
        font-size: 1.6rem !important;
        font-weight: 600;
        font-family: 'Anek Latin', sans-serif !important;
        color: #174a30 !important;
    }
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        line-height: 1.25;
    }
    [data-testid="stMetricLabel"] p { color: #466052 !important; }
    .stTabs [data-baseweb="tab-list"] { gap: 1.8rem; }
    .stTabs [data-baseweb="tab"] p { font-size: 1.05rem; }
    .stTabs [aria-selected="true"] p { font-weight: 600; color: #174a30; }
    [data-testid="stExpander"] details { border-color: #d3dfcf; border-radius: 14px; }
    [data-testid="stBaseButton-primary"] {
        background: #174a30; border-color: #174a30; border-radius: 99px; min-height: 3rem;
    }
    [data-testid="stBaseButton-primary"]:hover { background: #0e3421; border-color: #0e3421; }
    [data-testid="stBaseButton-primary"] p { color: #fff; font-size: 1.1rem; font-weight: 600; }
    [data-testid="stBaseButton-secondary"] { border-radius: 99px; }

    .yield-card {
        display: grid;
        grid-template-columns: minmax(0, 2fr) minmax(0, 3fr);
        gap: 1.5rem 3rem;
        align-items: center;
        background: #174a30;
        border-radius: 22px;
        padding: 2rem 2.4rem;
        margin: 0.75rem 0 1.25rem;
    }
    .yield-card p { color: #dcebd5; font-size: 1.05rem; line-height: 1.45; margin: 0; }
    .yield-card h2 {
        font-size: clamp(3.4rem, 7vw, 5.2rem) !important;
        font-stretch: 112%;
        line-height: 1 !important;
        color: #ffc93c !important;
        padding: 0 !important;
        margin: 0 !important;
        font-variant-numeric: tabular-nums;
    }
    .yield-card .unit { font-size: 1.25rem; color: #fff; }
    .yield-card .pick { margin-top: 0.8rem; }
    .yield-card .delta { margin-top: 0.4rem; color: #ffe39a; }
    .range { position: relative; height: 1.1rem; border-radius: 99px; background: #2c6847; margin-top: 1.4rem; }
    .range i { position: absolute; top: 0; bottom: 0; border-radius: 99px; background: #7cc08a; }
    .range b {
        position: absolute; top: -0.6rem; bottom: -0.6rem; width: 8px; margin-left: -4px;
        border-radius: 99px; background: #ffc93c; box-shadow: 0 0 0 3px #174a30;
    }
    .ends { display: flex; justify-content: space-between; margin: 0.7rem 0 0.8rem; color: #dcebd5; }

    .weather-card, .forecast-card { background: #fff; border-radius: 12px; padding: 0.7rem 1rem; line-height: 1.5; }
    .risk-badge {
        display: inline-block;
        padding: 0.2rem 0.8rem;
        border-radius: 99px;
        font-size: 0.95rem;
        font-weight: 600;
        margin: 0.4rem 0;
    }
    .risk-CRITICAL { background: #f6c9c2; color: #7a1a10; }
    .risk-HIGH { background: #fbd8c0; color: #7c3206; }
    .risk-MODERATE { background: #ffe9ad; color: #5f4300; }
    .risk-LOW, .risk-OPTIMAL { background: #cfe8cd; color: #174a30; }

    .steps { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem 2.5rem; margin: 1rem 0 2rem; }
    .steps h3 { font-size: 1.3rem; padding: 0; margin: 0 0 0.25rem; }
    .steps p { color: #466052; margin: 0; font-size: 1.05rem; }
    @media (max-width: 760px) {
        .hero { padding: 1rem 1rem 7rem; }
        .yield-card, .steps { grid-template-columns: minmax(0, 1fr); }
        .yield-card { padding: 1.5rem; }
    }
</style>
""".replace("SCENE", f"url({SCENE_URI})"),
    unsafe_allow_html=True,
)

plt.style.use("default")
plt.rcParams.update({
    "figure.facecolor": "#fdfdf8", "axes.facecolor": "#fdfdf8",
    "axes.edgecolor": "#d3dfcf", "text.color": "#14301f",
    "axes.labelcolor": "#14301f", "xtick.color": "#466052",
    "ytick.color": "#466052", "grid.color": "#d3dfcf", "font.family": "sans-serif",
})


# =========================================================================
#  SECTION 3 — Helpers
# =========================================================================

COLUMN_DISPLAY: Dict[str, str] = {
    "crop": "Crop", "state": "State", "season": "Season",
    "crop_year": "Year", "area": "District crop area (ha)",
    "yield": "Yield (q/ha)", "mean_temperature": "Avg Temp (\u00b0C)",
    "total_precipitation": "Season Rainfall (mm)",
    "mean_relative_humidity": "Humidity (%)",
    "mean_solar_radiation": "Solar Rad (MJ/m\u00b2/day)",
    "irrigation_coverage_pct": "Irrigation (%)",
    "npk_consumption_kg_per_ha": "NPK (kg/ha)",
}


def friendly_name(col: str) -> str:
    return COLUMN_DISPLAY.get(col, col.replace("_", " ").title())


def pretty(value: Any) -> str:
    """Dataset names are upper case: 'RAPESEED &MUSTARD' -> 'Rapeseed & Mustard'."""
    return str(value).replace(" &", " & ").replace("(", " (").title()


def recolour_waterfall(fig) -> None:
    """Swap SHAP's pink and blue for the dashboard's green and amber."""
    swap = {"#ff0051": "#2f7d4f", "#008bfb": "#c77700"}
    to_hex = matplotlib.colors.to_hex
    for patch in [p for ax in fig.axes for p in ax.patches]:
        colour = swap.get(to_hex(patch.get_facecolor()))
        if colour:
            patch.set_color(colour)
    for text in [t for ax in fig.axes for t in ax.texts]:
        text.set_color(swap.get(to_hex(text.get_color()), text.get_color()))


def same_selection(inputs: Dict[str, Any]) -> pd.DataFrame:
    """Recorded harvests for the chosen crop, state and season."""
    match = np.logical_and.reduce(
        [dataset[k] == inputs.get(k) for k in ("crop", "state", "season")]
    )
    return dataset[match]


def recorded_range_html(prediction: float, inputs: Dict[str, Any]) -> str:
    """Show the estimate against recorded yields for the same selection."""
    if dataset is None:
        return ""
    yields = same_selection(inputs)["yield"]
    if len(yields) < 10:
        return (
            "<div><p>There are too few recorded harvests for this crop, state "
            "and season to compare with. Treat this estimate with extra care.</p></div>"
        )
    low, mid, high = yields.quantile([0.1, 0.5, 0.9])
    top = max(high, prediction) * 1.15 or 1.0
    return (
        f'<div><p>Compared with recorded harvests</p><div class="range">'
        f'<i style="left:{low / top:.1%};width:{(high - low) / top:.1%}"></i>'
        f'<b style="left:{prediction / top:.1%}"></b></div>'
        f'<div class="ends"><span>0</span><span>{top:,.0f} q/ha</span></div>'
        f"<p>Eight in ten gave {low:,.1f} to {high:,.1f} (green band), with "
        f"{mid:,.1f} in the middle, from {len(yields):,} records.</p></div>"
    )


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = []
    for col in df.columns:
        new_col = col.strip().lower()
        new_col = re.sub(r"[^a-z0-9]+", "_", new_col)
        cleaned.append(new_col.strip("_"))
    df.columns = cleaned
    rename_map = {}
    for col in df.columns:
        if col.startswith("costof_"):
            rename_map[col] = "cost_of_" + col[len("costof_"):]
    if rename_map:
        df.rename(columns=rename_map, inplace=True)
    yield_candidates = [c for c in df.columns if "yield" in c]
    if yield_candidates and yield_candidates[0] != "yield":
        df.rename(columns={yield_candidates[0]: "yield"}, inplace=True)
    for exc in ["production", "district"]:
        if exc in df.columns:
            df.drop(columns=[exc], inplace=True)
    return df


def _risk_badge_html(level: str, text: str) -> str:
    return f'<span class="risk-badge risk-{level}">{text}</span>'


def _level(value: float, thresholds: Tuple[float, ...]) -> str:
    names = ("Very High", "High", "Moderate", "Low")
    return next((n for n, t in zip(names, thresholds) if value >= t), "Very Low")


def _fmt_int(val: float) -> str:
    """Format number as int if close to whole, else 1 decimal place."""
    if abs(val - round(val)) < 0.05:
        return f"{int(round(val))}"
    return f"{val:.1f}"


def _source_badge_user() -> str:
    return "Your input"


def _source_badge_state() -> str:
    return "State default"


# =========================================================================
#  SECTION 4 — Cached Resources
# =========================================================================

@st.cache_data
def load_schema():
    if not SCHEMA_PATH.exists():
        return None
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        return json_lib.load(f)


@st.cache_resource
def load_preprocessor():
    path = MODELS_DIR / "preprocessor.pkl"
    if not path.exists():
        return None
    try:
        return joblib.load(str(path))
    except Exception:
        pass
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def _fix_xgb_base_score(booster):
    try:
        config = json_lib.loads(booster.save_config())
        bs = config.get("learner", {}).get("learner_model_param", {}).get("base_score", "")
        if not isinstance(bs, str) or not bs.strip().startswith("["):
            return booster
        inner = bs.strip().strip("[]").split(",")[0].strip()
        bs_float = float(inner)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as tmp:
            tmp_path = tmp.name
        booster.save_model(tmp_path)
        with open(tmp_path, "r") as f:
            model_data = json_lib.load(f)
        try:
            model_data["learner"]["learner_model_param"]["base_score"] = str(bs_float)
        except (KeyError, TypeError):
            os.unlink(tmp_path)
            return booster
        with open(tmp_path, "w") as f:
            json_lib.dump(model_data, f)
        fixed = xgb.Booster()
        fixed.load_model(tmp_path)
        os.unlink(tmp_path)
        return fixed
    except Exception:
        return booster


@st.cache_resource
def load_booster():
    if not HAS_XGB:
        return None
    for fname in ("model.json", "model.ubj"):
        path = MODELS_DIR / fname
        if path.exists():
            try:
                booster = xgb.Booster()
                booster.load_model(str(path))
                booster = _fix_xgb_base_score(booster)
                print(f"[DEBUG] Loaded XGBoost model from {fname}, "
                      f"num_features={int(booster.num_features())}")
                return booster
            except Exception:
                continue
    return None


def shap_contributions(booster, X_arr, feature_names, inputs) -> Tuple[np.ndarray, float]:
    """Exact SHAP value of each input for one row, and the baseline they add to.

    The model sees one column per crop, state and season. Their values are summed
    so that, for example, "not onion" counts towards the effect of the crop.

    XGBoost computes these itself. shap.TreeExplainer cannot read models saved
    by XGBoost 3, and sampling explainers give different values on every run.
    """
    dmat = xgb.DMatrix(X_arr, feature_names=feature_names or None)
    row = booster.predict(dmat, pred_contribs=True)[0]
    totals = dict.fromkeys(inputs, 0.0)
    for name, value in zip(feature_names, row[:-1]):
        kind, _, rest = name.partition("__")
        source = rest if kind == "num" else next(
            c for c in inputs if rest.startswith(f"{c}_")
        )
        totals[source] += float(value)
    return np.array(list(totals.values())), float(row[-1])


# Most points a scatter chart sends to the browser.
MAX_POINTS = 5000


@st.cache_data
def load_dataset():
    """Load dataset for Data Insights tab. Returns None if unavailable (cloud-safe)."""
    # Only the full dataset: the held-out split depends on its row order.
    search_paths = [DATA_RAW_DIR / "crop_production_india.csv"]
    for path in search_paths:
        if path.exists():
            try:
                df = pd.read_csv(path)
                df = clean_columns(df)
                if "state" in df.columns:
                    missing_wx = [c for c in WEATHER_FEATURES if c not in df.columns]
                    if missing_wx:
                        try:
                            df = add_season_weather(df)
                        except Exception:
                            for feat in WEATHER_FEATURES:
                                if feat not in df.columns:
                                    df[feat] = np.nan
                    if IRRIGATION_FEATURE not in df.columns:
                        try:
                            df = enrich_dataframe_with_irrigation(df, state_col="state")
                        except Exception:
                            df[IRRIGATION_FEATURE] = np.nan
                    if FERTILIZER_FEATURE not in df.columns:
                        try:
                            df = enrich_dataframe_with_fertilizer(df, state_col="state")
                        except Exception:
                            df[FERTILIZER_FEATURE] = np.nan
                return df
            except Exception:
                continue
    return None


def predict_yield(booster, preprocessor, input_df, feature_names):
    """Run prediction with full debug logging for cloud diagnosis."""
    try:
        print(f"[DEBUG] Input columns: {list(input_df.columns)}")
        print(f"[DEBUG] Input shape: {input_df.shape}")
        print(f"[DEBUG] Input dtypes: {dict(input_df.dtypes)}")

        X_t = preprocessor.transform(input_df)
        if hasattr(X_t, "toarray"):
            X_t = X_t.toarray()
        X_arr = np.asarray(X_t, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)

        n_cols = X_arr.shape[1]
        n_model = int(booster.num_features())
        n_schema = len(feature_names) if feature_names else 0

        print(f"[DEBUG] Preprocessor output: {n_cols} features")
        print(f"[DEBUG] Model expects: {n_model} features")
        print(f"[DEBUG] Schema says: {n_schema} features")
        print(f"[DEBUG] Preprocessor type: {type(preprocessor).__name__}")

        if n_cols != n_model:
            print(f"[ERROR] FEATURE MISMATCH: preprocessor={n_cols}, model={n_model}")
            st.error(
                f"Feature mismatch: preprocessor outputs {n_cols} features, "
                f"but model expects {n_model}. Rebuild with: "
                f"`python -m src.pipeline.train_pipeline` then "
                f"`python scripts/rebuild_schema.py`"
            )
            return None, X_arr

        dmat = xgb.DMatrix(X_arr, feature_names=feature_names or None)
        pred = float(booster.predict(dmat)[0])
        print(f"[DEBUG] Prediction: {pred:.4f} q/ha")
        return pred, X_arr

    except Exception as e:
        print(f"[ERROR] predict_yield failed: {e}")
        print(traceback.format_exc())
        st.error(f"Prediction error: {e}")
        return None, None


def compute_evaluation_metrics():
    """Score the model on the rows held out from training.

    Returns None if the model or dataset is unavailable.
    """
    try:
        schema_local = load_schema()
        preprocessor_local = load_preprocessor()
        booster_local = load_booster()
        df = load_dataset()
        if df is None or not all((schema_local, preprocessor_local, booster_local)):
            return None

        _, test_df = split_train_test(df)
        y_true = test_df["yield"].to_numpy(dtype=np.float64)
        X_t = preprocessor_local.transform(test_df[schema_local["feature_columns"]])
        if hasattr(X_t, "toarray"):
            X_t = X_t.toarray()
        dmat = xgb.DMatrix(
            np.asarray(X_t, dtype=np.float32),
            feature_names=schema_local.get("output_feature_names") or None,
        )
        y_pred = booster_local.predict(dmat).astype(np.float64)
        return {
            **regression_metrics(y_true, y_pred),
            "n_samples": len(y_true),
            "y_true": y_true.tolist(),
            "y_pred": y_pred.tolist(),
            "per_crop": per_crop_metrics(test_df["crop"], y_true, y_pred),
        }
    except Exception as exc:
        print(f"[ERROR] Could not compute metrics: {exc}")
        return None


# =========================================================================
#  SECTION 5 — Load Everything
# =========================================================================

schema = load_schema()
preprocessor = load_preprocessor()
booster = load_booster()
dataset = load_dataset()
metrics = compute_evaluation_metrics()

SCHEMA_OK = schema is not None
BOOSTER_OK = booster is not None
PREPROC_OK = preprocessor is not None
SHAP_OK = HAS_SHAP and BOOSTER_OK
DATA_OK = dataset is not None
METRICS_OK = metrics is not None

feature_cols = schema["feature_columns"] if SCHEMA_OK else []
cat_cols = schema.get("categorical_columns", []) if SCHEMA_OK else []
num_cols = schema.get("numerical_columns", []) if SCHEMA_OK else []
target_col = schema.get("target_column", "") if SCHEMA_OK else ""
output_feature_names = schema.get("output_feature_names", []) if SCHEMA_OK else []
crop_col = schema.get("crop_column") if SCHEMA_OK else None
state_col = schema.get("state_column") if SCHEMA_OK else None

# Startup debug info
print(f"[DEBUG] Schema OK: {SCHEMA_OK}, Booster OK: {BOOSTER_OK}, "
      f"Preprocessor OK: {PREPROC_OK}")
if SCHEMA_OK:
    print(f"[DEBUG] Schema output features: {len(output_feature_names)}")
if BOOSTER_OK:
    print(f"[DEBUG] Model features: {int(booster.num_features())}")


# =========================================================================
#  SECTION 6 — Sidebar
# =========================================================================

predict_btn = False
user_inputs: Dict[str, Any] = {}
irrigation_source = "state-avg"
npk_source = "state-avg"
use_forecast = False

with st.sidebar:
    st.markdown("## Crop Yield Predictor")
    st.caption("214K district-level records \u00b7 Historical + Forecast")
    st.divider()

    if not SCHEMA_OK:
        st.error("Schema not found.")
    elif not BOOSTER_OK:
        st.error("Model not found.")
    elif not PREPROC_OK:
        st.error("Preprocessor not found.")
    else:
        # ── Weather Source Toggle ──
        weather_source = st.radio(
            "Weather Data Source",
            options=[
                "Historical Baseline (NASA POWER)",
                "Next-Season Forecast (Open-Meteo)",
            ],
            index=0,
        )
        use_forecast = weather_source.startswith("Next-Season")

        st.divider()

        # ── Crop & Location ──
        st.markdown("#### Crop & Location")
        for col in cat_cols:
            options = schema.get(f"unique_{col}", [])
            if options:
                user_inputs[col] = st.selectbox(
                    friendly_name(col), options=options, index=0,
                    format_func=str if col == "state" else pretty,
                )
            else:
                user_inputs[col] = st.text_input(friendly_name(col), value="")

        # Year slider
        year_options = schema.get("unique_crop_year", list(range(1997, 2023)))
        if not year_options:
            year_options = list(range(1997, 2023))
        if use_forecast:
            # The model cannot extrapolate its year trend past the training data.
            year_val = int(max(year_options))
        else:
            year_val = st.slider(
                "Crop Year",
                int(min(year_options)),
                int(max(year_options)),
                int(max(year_options)),
                step=1,
                help="Year the season starts in",
            )
        user_inputs["crop_year"] = int(year_val)

        selected_state = user_inputs.get("state", "")
        selected_season = user_inputs.get("season", "KHARIF")
        selected_year = user_inputs.get("crop_year", None)

        st.divider()

        # ── Weather Preview + Refresh (grouped together) ──
        if selected_state:
            try:
                if use_forecast:
                    wx_preview = get_forecast_for_state(
                        selected_state, selected_season
                    )
                    lat, lon = get_coordinates(selected_state)
                    st.markdown(
                        f'<div class="forecast-card">'
                        f'<small>Open-Meteo ({lat:.1f}, {lon:.1f})</small><br>'
                        f'<small>T: {wx_preview["mean_temperature"]:.1f}\u00b0C | '
                        f'R: {_fmt_int(wx_preview["total_precipitation"])}mm | '
                        f'H: {wx_preview["mean_relative_humidity"]:.0f}%</small><br>'
                        f'<small>{wx_preview.get("forecast_confidence", "N/A")} '
                        f'confidence \u00b7 {wx_preview["season_period"]}</small>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    if wx_preview.get("warning"):
                        st.caption(f"{wx_preview['warning']}")
                else:
                    wx_preview = get_season_weather(
                        str(selected_state), selected_season, selected_year
                    )
                    lat, lon = get_coordinates(str(selected_state))
                    st.markdown(
                        f'<div class="weather-card">'
                        f'<small>NASA POWER ({lat:.1f}, {lon:.1f}) '
                        f"\u2014 {season_label(season_months(selected_season, selected_year))}</small><br>"
                        f'<small>T: {wx_preview["mean_temperature"]:.1f}\u00b0C | '
                        f'R: {_fmt_int(wx_preview["total_precipitation"])}mm | '
                        f'H: {wx_preview["mean_relative_humidity"]:.0f}%</small>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                if not use_forecast:
                    # Risk thresholds are annual, so use the calendar year.
                    risk_result = assess_state_risk(
                        str(selected_state),
                        weather=get_weather_for_state(
                            str(selected_state), year=selected_year
                        ),
                    )
                    st.markdown(
                        _risk_badge_html(
                            risk_result.overall_risk,
                            f"{risk_result.overall_risk.title()} weather risk",
                        ),
                        unsafe_allow_html=True,
                    )

                if use_forecast and st.button(
                    "Refresh forecast",
                    use_container_width=True,
                    help="Fetch the latest forecast",
                ):
                    from src.components.forecast_data import clear_cache

                    clear_cache()
                    st.rerun()

            except Exception:
                pass

        st.divider()

        # ── Your Farm ──
        st.markdown("#### Your Farm")

        farm_area = st.number_input(
            "Area (Hectares)",
            min_value=0.1,
            max_value=10000.0,
            value=1.0,
            step=0.5,
            format="%.1f",
            help="Used to work out your total harvest. It does not change the "
            "yield per hectare.",
        )
        user_inputs["area"] = typical_area(
            *(user_inputs.get(k) for k in ("crop", "state", "season"))
        )

        state_irr_avg = 40.0
        state_npk_avg = 120.0
        if selected_state:
            try:
                state_irr_avg = get_irrigation_for_state(str(selected_state))
            except Exception:
                pass
            try:
                state_npk_avg = get_fertilizer_for_state(str(selected_state))
            except Exception:
                pass

        override_irr_npk = st.checkbox(
            "Override state averages",
            value=False,
            help="Check to enter your own irrigation and fertilizer values instead of state defaults",
        )

        if override_irr_npk:
            user_irr = st.slider(
                "Irrigation Coverage (%)",
                min_value=0,
                max_value=100,
                value=int(round(state_irr_avg)),
                step=5,
                help="Percentage of your farm that is irrigated",
            )
            st.caption(f"State default: {state_irr_avg:.0f}%")
            user_inputs[IRRIGATION_FEATURE] = float(user_irr)
            irrigation_source = "user"

            user_npk = st.number_input(
                "NPK Fertilizer (kg/ha)",
                min_value=0.0,
                max_value=500.0,
                value=state_npk_avg,
                step=10.0,
                format="%.0f",
                help="Your NPK consumption per hectare",
            )
            st.caption(f"State default: {state_npk_avg:.0f} kg/ha")
            user_inputs[FERTILIZER_FEATURE] = float(user_npk)
            npk_source = "user"
        else:
            user_inputs[IRRIGATION_FEATURE] = state_irr_avg
            user_inputs[FERTILIZER_FEATURE] = state_npk_avg
            irrigation_source = "state-avg"
            npk_source = "state-avg"

        # Auto-fill weather features
        weather_error = None
        season_text = ""
        if selected_state:
            try:
                if use_forecast:
                    wx = get_forecast_for_state(selected_state, selected_season)
                    season_text = wx.get("season_period", "")
                else:
                    wx = get_season_weather(
                        str(selected_state), selected_season, selected_year
                    )
                    season_text = season_label(
                        season_months(selected_season, selected_year)
                    )
                if not is_complete_weather(wx):
                    raise ValueError("weather data is incomplete")
                for feat in WEATHER_FEATURES:
                    user_inputs[feat] = wx[feat]
            except Exception as exc:
                weather_error = str(exc)

        st.divider()
        predict_btn = st.button(
            "Predict Yield",
            type="primary",
            use_container_width=True,
        )
        if weather_error:
            # Never predict from made-up weather. Clicking again retries.
            predict_btn = False
            print(f"[ERROR] Weather unavailable: {weather_error}")
            st.error(
                "Weather data is unavailable for this selection, so no "
                f"prediction can be made. {weather_error}. Click Predict Yield "
                "to retry, or choose another season, year or weather source."
            )


# =========================================================================
#  SECTION 7 — Main Content
# =========================================================================

st.markdown(
    '<div class="hero"><div><h1>What yield can you expect?</h1>'
    "<p>Estimates for 15 crops in 33 states and union territories, from "
    "214,000 district harvest records.</p></div></div>",
    unsafe_allow_html=True,
)

if not SCHEMA_OK or not BOOSTER_OK or not PREPROC_OK:
    st.error(
        "**Setup required.**\n\n"
        "One or more model files missing from `models/` directory.\n\n"
        "Required files:\n"
        "- `feature_schema.json`\n"
        "- `model.json`\n"
        "- `preprocessor.pkl`\n\n"
        "Run locally: `python -m src.pipeline.train_pipeline` then "
        "`python scripts/rebuild_schema.py`"
    )
    st.stop()

tab_predict, tab_shap, tab_data, tab_info = st.tabs(
    ["Prediction", "SHAP Explainability", "Data Insights", "Model Info"]
)


# =====================  TAB 1 — PREDICTION  ==============================
with tab_predict:
    if predict_btn:
        input_df = pd.DataFrame([user_inputs], columns=feature_cols)
        prediction, X_arr = predict_yield(
            booster, preprocessor, input_df, output_feature_names
        )

        hist_pred = None
        if use_forecast and prediction is not None:
            hist_inputs = dict(user_inputs)
            try:
                hist_wx = get_season_normal(str(selected_state), selected_season)
                for feat in WEATHER_FEATURES:
                    hist_inputs[feat] = hist_wx.get(feat, 0.0)
                hist_df = pd.DataFrame([hist_inputs], columns=feature_cols)
                hist_pred, _ = predict_yield(
                    booster, preprocessor, hist_df, output_feature_names
                )
                if hist_pred is not None:
                    hist_pred = max(0.0, hist_pred)
            except Exception:
                pass

        if prediction is not None:
            prediction = max(0.0, prediction)

            delta_html = ""
            if use_forecast and hist_pred is not None:
                delta = prediction - hist_pred
                if abs(delta) > 1.0:
                    delta_html = (
                        f'<p class="delta">{delta:+.2f} q/ha vs normal weather</p>'
                    )

            source_badge = "Forecast weather" if use_forecast else "Recorded weather"
            inputs_line = (
                f"{pretty(user_inputs.get('crop', 'N/A'))} \u00b7 "
                f"{user_inputs.get('state', 'N/A')} \u00b7 "
                f"{pretty(user_inputs.get('season', 'N/A'))} "
                f"({season_text})"
            )
            harvest = prediction * farm_area
            harvest_text = f"{harvest:,.{0 if harvest >= 100 else 1}f}"
            st.markdown(
                f'<div class="yield-card"><div>'
                f"<h2>{prediction:,.1f}</h2>"
                f'<p class="unit">quintals per hectare</p>'
                f'<p class="unit">About {harvest_text} quintals from '
                f"{farm_area:,.1f}\u00a0ha</p>"
                f'<p class="pick">{inputs_line}</p>'
                f"<p>{source_badge}</p>"
                f"{delta_html}"
                f"</div>{recorded_range_html(prediction, user_inputs)}</div>",
                unsafe_allow_html=True,
            )

            # ── Climate context ──
            if selected_state:
                try:
                    if use_forecast:
                        fc = get_forecast_for_state(
                            str(selected_state), selected_season
                        )
                        spread = fc.get("forecast_spread", {})
                        delta = fc.get("historical_delta", {})

                        st.markdown(
                            f"#### Climate Forecast \u2014 "
                            f"{selected_state}, {fc['season_period']}"
                        )
                        st.caption(
                            f"Confidence: {fc['forecast_confidence']} "
                            f"\u00b7 {fc['observed_pct']:.0f}% of the season observed, "
                            f"{fc['coverage_pct']:.0f}% forecast, "
                            f"{fc['normal_pct']:.0f}% assumed normal "
                            f"\u00b7 Weather data by Open-Meteo.com (CC BY 4.0)"
                        )
                        if fc.get("warning"):
                            st.warning(fc["warning"])

                        wc1, wc2, wc3, wc4 = st.columns(4)

                        tv = fc["mean_temperature"]
                        ts = spread.get("mean_temperature", 0)
                        td = delta.get("mean_temperature", 0) if delta else 0
                        wc1.metric(
                            "Temperature",
                            f"{tv:.1f} \u00b0C \u00b1\u00a0{ts:.1f}",
                            delta=(
                                f"{td:+.1f}\u00b0C vs normal"
                                if abs(td) > 0.3
                                else None
                            ),
                            delta_color="inverse" if td > 2 else "normal",
                            help="Temperature \u00b1 usual year-to-year variation",
                        )

                        rv = fc["total_precipitation"]
                        rs = spread.get("total_precipitation", 0)
                        rd = delta.get("total_precipitation", 0) if delta else 0
                        wc2.metric(
                            "Rainfall",
                            f"{_fmt_int(rv)}mm \u00b1\u00a0{_fmt_int(rs)}",
                            delta=(
                                f"{rd:+.0f}mm vs normal" if abs(rd) > 50 else None
                            ),
                            delta_color="off",
                            help="Season rainfall \u00b1 usual year-to-year variation",
                        )

                        hv = fc["mean_relative_humidity"]
                        hs = spread.get("mean_relative_humidity", 0)
                        hd = delta.get("mean_relative_humidity", 0) if delta else 0
                        wc3.metric(
                            "Humidity",
                            f"{hv:.0f}% \u00b1\u00a0{hs:.0f}",
                            delta=(
                                f"{hd:+.1f}% vs normal" if abs(hd) > 2 else None
                            ),
                            help="Relative humidity \u00b1 usual year-to-year variation",
                        )

                        sv = fc["mean_solar_radiation"]
                        ss = spread.get("mean_solar_radiation", 0)
                        sd = delta.get("mean_solar_radiation", 0) if delta else 0
                        wc4.metric(
                            "Solar Radiation",
                            f"{sv:.1f} MJ/m\u00b2/d \u00b1\u00a0{ss:.1f}",
                            delta=(
                                f"{sd:+.1f} vs normal" if abs(sd) > 0.5 else None
                            ),
                            help="Shortwave irradiance \u00b1 usual year-to-year variation",
                        )

                    else:
                        wx = get_season_weather(
                            str(selected_state), selected_season, selected_year
                        )
                        lat, lon = get_coordinates(str(selected_state))
                        st.markdown(
                            f"#### Climate Context \u2014 "
                            f"{selected_state}, "
                            f"{season_label(season_months(selected_season, selected_year))}"
                        )
                        st.caption(f"NASA POWER ({lat:.2f}\u00b0N, {lon:.2f}\u00b0E)")
                        wc1, wc2, wc3, wc4 = st.columns(4)
                        wc1.metric("Avg Temperature", f"{wx['mean_temperature']:.1f} \u00b0C")
                        wc2.metric("Season Rainfall", f"{_fmt_int(wx['total_precipitation'])} mm")
                        wc3.metric("Relative Humidity", f"{wx['mean_relative_humidity']:.0f}%")
                        wc4.metric(
                            "Solar Radiation",
                            f"{wx['mean_solar_radiation']:.1f} MJ/m\u00b2/day",
                        )

                    # Agricultural Inputs with source badges
                    irr_val = user_inputs.get(IRRIGATION_FEATURE, state_irr_avg)
                    irr_cat = _level(irr_val, (80, 60, 40, 20))
                    irr_badge = (
                        _source_badge_user()
                        if irrigation_source == "user"
                        else _source_badge_state()
                    )

                    npk_val = user_inputs.get(FERTILIZER_FEATURE, state_npk_avg)
                    npk_cat = _level(npk_val, (200, 150, 100, 50))
                    npk_badge = (
                        _source_badge_user()
                        if npk_source == "user"
                        else _source_badge_state()
                    )

                    st.markdown("#### Agricultural Inputs")
                    ic1, ic2, ic3, ic4 = st.columns(4)
                    ic1.metric("Irrigation", f"{irr_val:.0f}%")
                    ic2.metric(
                        "Irrigation Level",
                        f"{irr_cat}",
                        help=irr_badge,
                    )
                    ic3.metric("NPK Fertilizer", f"{npk_val:.0f} kg/ha")
                    ic4.metric(
                        "NPK Level",
                        f"{npk_cat}",
                        help=npk_badge,
                    )

                    st.caption(
                        f"Irrigation: {irr_badge} "
                        f"\u00b7 NPK: {npk_badge}"
                    )

                except Exception:
                    pass

                if not use_forecast:
                    try:
                        risk = assess_state_risk(str(selected_state))
                        st.markdown("#### Weather Risk Assessment")
                        st.markdown(
                            _risk_badge_html(
                                risk.overall_risk,
                                f"Overall: {risk.overall_risk.title()}",
                            ),
                            unsafe_allow_html=True,
                        )
                        if risk.alerts:
                            for alert in risk.alerts:
                                color_map = {
                                    "CRITICAL": "error",
                                    "HIGH": "error",
                                    "MODERATE": "warning",
                                }
                                fn = getattr(
                                    st, color_map.get(alert.level, "info")
                                )
                                fn(
                                    f"**{alert.title}** "
                                    f"({alert.level})\n\n{alert.message}"
                                )
                        else:
                            st.success(
                                f"All indicators within normal range."
                            )
                    except Exception:
                        pass

            # Input summary with Source column
            st.markdown("#### Input Summary")
            summary_rows = []
            for col_name in feature_cols:
                val = user_inputs.get(col_name, "")
                display_val = friendly_name(col_name)

                if col_name == IRRIGATION_FEATURE:
                    src = (
                        _source_badge_user()
                        if irrigation_source == "user"
                        else _source_badge_state()
                    )
                elif col_name == FERTILIZER_FEATURE:
                    src = (
                        _source_badge_user()
                        if npk_source == "user"
                        else _source_badge_state()
                    )
                elif col_name == "area":
                    src = "Typical for this selection"
                elif col_name in WEATHER_FEATURES:
                    src = (
                        "Forecast" if use_forecast else "Historical"
                    )
                elif col_name in ("crop", "state", "season", "crop_year"):
                    src = _source_badge_user()
                else:
                    src = "\u2014"

                if isinstance(val, float):
                    if abs(val - round(val)) < 0.05:
                        fmt_val = f"{int(round(val))}"
                    else:
                        fmt_val = f"{val:.1f}"
                else:
                    fmt_val = str(val)

                if col_name == "crop_year" and use_forecast:
                    fmt_val = f"{fmt_val} (latest training year)"
                    src = "\u2014"

                summary_rows.append(
                    {"Feature": display_val, "Value": fmt_val, "Source": src}
                )

            st.dataframe(
                pd.DataFrame(summary_rows), width="stretch", hide_index=True
            )
        else:
            # Error already shown by predict_yield function
            pass
    else:
        st.markdown(
            '<div class="steps">'
            "<div><h3>Choose the weather</h3><p>Use a past season from 1997 to "
            "2022, or a forecast for the next one.</p></div>"
            "<div><h3>Describe the crop</h3><p>Pick the crop, state and season, "
            "then your farm's area for the total harvest.</p></div>"
            "<div><h3>Press Predict Yield</h3><p>See the estimate next to recorded "
            "harvests, and what pushed it up or down.</p></div></div>",
            unsafe_allow_html=True,
        )
        st.info("Set your farm details in the sidebar, then press **Predict Yield**.")


# =====================  TAB 2 — SHAP  ====================================
with tab_shap:
    st.markdown("#### Model Explainability (SHAP)")
    st.caption("How far each input moved the estimate above or below the model's "
        "baseline, in quintals per hectare.")

    if not SHAP_OK:
        st.warning("SHAP unavailable.")
    elif not predict_btn:
        st.info("Run a prediction first.")
    else:
        input_df = pd.DataFrame([user_inputs], columns=feature_cols)
        _, X_arr = predict_yield(
            booster, preprocessor, input_df, output_feature_names
        )
        if X_arr is not None:
            try:
                shap_vals_single, expected = shap_contributions(
                    booster, X_arr, output_feature_names, feature_cols
                )
                labels = [
                    f"{friendly_name(c)}: "
                    f"{user_inputs[c] if c == 'state' else pretty(user_inputs[c])}"
                    if c in cat_cols
                    else friendly_name(c)
                    for c in feature_cols
                ]

                col_w, col_b = st.columns(2)
                with col_w:
                    st.markdown("##### Waterfall")
                    try:
                        explanation = shap.Explanation(
                            values=shap_vals_single,
                            base_values=expected,
                            feature_names=labels,
                        )
                        fig_wf, _ = plt.subplots(
                            figsize=(
                                8,
                                max(4, len(labels) * 0.45),
                            )
                        )
                        shap.plots.waterfall(
                            explanation,
                            max_display=len(labels),
                            show=False,
                        )
                        recolour_waterfall(fig_wf)
                        st.pyplot(fig_wf)
                        plt.close("all")
                    except Exception as exc:
                        st.warning(f"Waterfall unavailable: {exc}")

                with col_b:
                    st.markdown("##### Feature Importance (|SHAP|)")
                    try:
                        importance = (
                            pd.DataFrame(
                                {
                                    "feature": labels,
                                    "importance": np.abs(shap_vals_single),
                                }
                            )
                            .sort_values("importance", ascending=True)
                        )
                        fig_bar = px.bar(
                            importance,
                            x="importance",
                            y="feature",
                            orientation="h",
                            color="importance",
                            color_continuous_scale=["#a9d3a4", "#2f7d4f", "#174a30"],
                        )
                        fig_bar.update_layout(
                            height=max(300, len(importance) * 28),
                            margin=dict(l=10, r=10, t=10, b=10),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                            font={
                                "family": "Anek Latin, sans-serif",
                                "color": "#14301f",
                            },
                            coloraxis_showscale=False,
                            xaxis_title="|SHAP value|",
                            yaxis_title="",
                        )
                        fig_bar.update_xaxes(gridcolor="#d3dfcf")
                        fig_bar.update_yaxes(gridcolor="rgba(0,0,0,0)")
                        st.plotly_chart(fig_bar, width="stretch")
                    except Exception as exc:
                        st.warning(f"Feature importance unavailable: {exc}")

                st.markdown("##### Prediction Breakdown")
                mc1, mc2, mc3 = st.columns(3)
                mc1.metric("Baseline", f"{expected:.2f} q/ha")
                mc2.metric(
                    "SHAP contribution", f"{shap_vals_single.sum():+.2f} q/ha"
                )
                mc3.metric(
                    "Final Prediction",
                    f"{expected + shap_vals_single.sum():.2f} q/ha",
                )

                with st.expander("Raw SHAP values"):
                    shap_df = pd.DataFrame(
                        {
                            "Feature": labels,
                            "SHAP Value": shap_vals_single,
                            "|SHAP|": np.abs(shap_vals_single),
                            "Direction": [
                                "Increases" if v > 0 else "Decreases"
                                for v in shap_vals_single
                            ],
                        }
                    ).sort_values("|SHAP|", ascending=False)
                    st.dataframe(
                        shap_df, width="stretch", hide_index=True
                    )
            except Exception as exc:
                st.error(f"SHAP failed: {exc}")


# =====================  TAB 3 — DATA INSIGHTS  ===========================
with tab_data:
    st.markdown("#### Dataset Insights (214K rows)")

    if not DATA_OK:
        st.warning(
            "Dataset not available on this deployment. "
            "Data Insights requires the raw CSV file at "
            "`data/raw/crop_production_india.csv`. "
            "The Prediction, SHAP, and Model Info tabs work without it."
        )
    else:
        df = dataset.copy()

        if crop_col and crop_col in df.columns:
            all_crops = sorted(df[crop_col].dropna().unique().tolist())
            crop_filter = st.multiselect(
                "Filter Crops", options=all_crops, default=all_crops[:5],
                format_func=pretty,
            )
            if crop_filter:
                df = df[df[crop_col].isin(crop_filter)]
            df = df.assign(**{crop_col: df[crop_col].map(pretty)})

        col1, col2 = st.columns(2)
        with col1:
            if (
                crop_col
                and target_col
                and crop_col in df.columns
                and target_col in df.columns
            ):
                st.markdown("##### Average Yield by Crop")
                crop_yield = (
                    df.groupby(crop_col)[target_col]
                    .mean()
                    .sort_values(ascending=True)
                    .reset_index()
                )
                fig_crop = px.bar(
                    crop_yield,
                    x=target_col,
                    y=crop_col,
                    orientation="h",
                    color=target_col,
                    color_continuous_scale=["#a9d3a4", "#2f7d4f", "#174a30"],
                )
                fig_crop.update_layout(
                    height=380,
                    margin=dict(l=10, r=10, t=30, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font={
                        "family": "Anek Latin, sans-serif",
                        "color": "#14301f",
                    },
                    coloraxis_showscale=False,
                    xaxis=dict(gridcolor="#d3dfcf", title="Yield (q/ha)"),
                    yaxis=dict(gridcolor="rgba(0,0,0,0)", title=""),
                )
                st.plotly_chart(fig_crop, width="stretch")

        with col2:
            if (
                state_col
                and target_col
                and state_col in df.columns
                and target_col in df.columns
            ):
                st.markdown("##### Top States by Average Yield")
                state_yield = (
                    df.groupby(state_col)[target_col]
                    .mean()
                    .nlargest(15)
                    .sort_values(ascending=True)
                    .reset_index()
                )
                fig_state = px.bar(
                    state_yield,
                    x=target_col,
                    y=state_col,
                    orientation="h",
                    color=target_col,
                    color_continuous_scale=["#a9d3a4", "#2f7d4f", "#174a30"],
                )
                fig_state.update_layout(
                    height=380,
                    margin=dict(l=10, r=10, t=30, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font={
                        "family": "Anek Latin, sans-serif",
                        "color": "#14301f",
                    },
                    coloraxis_showscale=False,
                    xaxis=dict(gridcolor="#d3dfcf", title="Yield (q/ha)"),
                    yaxis=dict(gridcolor="rgba(0,0,0,0)", title=""),
                )
                st.plotly_chart(fig_state, width="stretch")

        if "crop_year" in df.columns and target_col in df.columns:
            with st.expander("Yield Trend Over Years"):
                yearly = df.groupby("crop_year")[target_col].mean().reset_index()
                fig_trend = px.line(
                    yearly,
                    x="crop_year",
                    y=target_col,
                    markers=True,
                    color_discrete_sequence=["#2f7d4f"],
                )
                fig_trend.update_layout(
                    height=300,
                    margin=dict(l=10, r=10, t=30, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font={
                        "family": "Anek Latin, sans-serif",
                        "color": "#14301f",
                    },
                    xaxis=dict(gridcolor="#d3dfcf", title="Year"),
                    yaxis=dict(gridcolor="#d3dfcf", title="Mean Yield (q/ha)"),
                )
                st.plotly_chart(fig_trend, width="stretch")

        if target_col and target_col in df.columns:
            with st.expander("Yield Distribution"):
                # Count here: sending every row would slow the browser.
                edges = np.histogram_bin_edges(df[target_col], bins=50)
                centres = (edges[:-1] + edges[1:]) / 2
                bins = np.clip(
                    np.digitize(df[target_col], edges) - 1, 0, len(centres) - 1
                )
                counts = (
                    df.assign(**{target_col: centres[bins]})
                    .groupby([crop_col, target_col], as_index=False)
                    .size()
                )
                fig_hist = px.bar(
                    counts,
                    x=target_col,
                    y="size",
                    color=crop_col,
                    opacity=0.7,
                    color_discrete_sequence=px.colors.qualitative.Set2,
                )
                fig_hist.update_layout(
                    height=350,
                    margin=dict(l=10, r=10, t=30, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font={
                        "family": "Anek Latin, sans-serif",
                        "color": "#14301f",
                    },
                    xaxis=dict(gridcolor="#d3dfcf", title="Yield (q/ha)"),
                    yaxis=dict(gridcolor="#d3dfcf", title="Count"),
                    bargap=0.05,
                )
                st.plotly_chart(fig_hist, width="stretch")

        if all(c in df.columns for c in WEATHER_FEATURES):
            with st.expander("Weather vs Yield (NASA POWER)"):
                wx_labels = {
                    "mean_temperature": "Avg Temp (\u00b0C)",
                    "total_precipitation": "Season Rainfall (mm)",
                    "mean_relative_humidity": "Humidity (%)",
                    "mean_solar_radiation": "Solar Rad (MJ/m\u00b2/day)",
                }
                available_wx = [
                    f for f in WEATHER_FEATURES if df[f].notna().any()
                ]
                if available_wx and target_col in df.columns:
                    wx_col = st.selectbox(
                        "Weather Feature",
                        options=available_wx,
                        format_func=lambda x: wx_labels.get(x, x),
                    )
                    fig_wx = px.scatter(
                        df.sample(min(MAX_POINTS, len(df)), random_state=0),
                        x=wx_col,
                        y=target_col,
                        color=(
                            crop_col if crop_col in df.columns else None
                        ),
                        opacity=0.5,
                        color_discrete_sequence=px.colors.qualitative.Set2,
                        labels={
                            wx_col: wx_labels.get(wx_col, wx_col),
                            target_col: "Yield (q/ha)",
                        },
                    )
                    fig_wx.update_layout(
                        height=400,
                        margin=dict(l=10, r=10, t=30, b=10),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font={
                            "family": "Anek Latin, sans-serif",
                            "color": "#14301f",
                        },
                        xaxis=dict(gridcolor="#d3dfcf"),
                        yaxis=dict(gridcolor="#d3dfcf"),
                        legend=dict(bgcolor="rgba(0,0,0,0)"),
                    )
                    st.plotly_chart(fig_wx, width="stretch")

        if IRRIGATION_FEATURE in df.columns:
            with st.expander("Irrigation Coverage"):
                if state_col in df.columns:
                    irr_by = (
                        df.groupby(state_col)[IRRIGATION_FEATURE]
                        .first()
                        .sort_values(ascending=True)
                        .reset_index()
                    )
                    fig_irr = px.bar(
                        irr_by,
                        x=IRRIGATION_FEATURE,
                        y=state_col,
                        orientation="h",
                        color=IRRIGATION_FEATURE,
                        color_continuous_scale=["#bfe0ea", "#2b7f9e"],
                    )
                    fig_irr.update_layout(
                        height=max(300, len(irr_by) * 22),
                        margin=dict(l=10, r=10, t=30, b=10),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font={
                            "family": "Anek Latin, sans-serif",
                            "color": "#14301f",
                        },
                        coloraxis_showscale=False,
                        xaxis=dict(
                            gridcolor="#d3dfcf",
                            title="Irrigation (%)",
                            range=[0, 100],
                        ),
                        yaxis=dict(gridcolor="rgba(0,0,0,0)", title=""),
                    )
                    st.plotly_chart(fig_irr, width="stretch")

        if FERTILIZER_FEATURE in df.columns:
            with st.expander("NPK Fertilizer Consumption"):
                if state_col in df.columns:
                    fert_by = (
                        df.groupby(state_col)[FERTILIZER_FEATURE]
                        .first()
                        .sort_values(ascending=True)
                        .reset_index()
                    )
                    fig_fert = px.bar(
                        fert_by,
                        x=FERTILIZER_FEATURE,
                        y=state_col,
                        orientation="h",
                        color=FERTILIZER_FEATURE,
                        color_continuous_scale=["#bfe0ea", "#2b7f9e"],
                    )
                    fig_fert.update_layout(
                        height=max(300, len(fert_by) * 22),
                        margin=dict(l=10, r=10, t=30, b=10),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font={
                            "family": "Anek Latin, sans-serif",
                            "color": "#14301f",
                        },
                        coloraxis_showscale=False,
                        xaxis=dict(gridcolor="#d3dfcf", title="NPK (kg/ha)"),
                        yaxis=dict(gridcolor="rgba(0,0,0,0)", title=""),
                    )
                    st.plotly_chart(fig_fert, width="stretch")

        with st.expander(
            "Weather Risk Alerts \u2014 All States", expanded=False
        ):
            # Expander content runs even when collapsed, and this needs a live
            # NASA call per state, so only load it when asked.
            load_risk = st.toggle("Load current risk for all states")
            try:
                all_assessments = []
                if load_risk:
                    with st.spinner("Fetching current weather for all states..."):
                        all_assessments = assess_all_states()
                    risk_counts: Dict[str, int] = {}
                    for a in all_assessments:
                        risk_counts[a.overall_risk] = (
                            risk_counts.get(a.overall_risk, 0) + 1
                        )
                    rc1, rc2, rc3, rc4 = st.columns(4)
                    rc1.metric(
                        "Critical/High",
                        risk_counts.get("CRITICAL", 0) + risk_counts.get("HIGH", 0),
                    )
                    rc2.metric("Moderate", risk_counts.get("MODERATE", 0))
                    rc3.metric(
                        "Low/Optimal",
                        risk_counts.get("LOW", 0) + risk_counts.get("OPTIMAL", 0),
                    )
                    rc4.metric("States", len(all_assessments))
                    risk_rows = []
                    for a in all_assessments:
                        alerts_str = (
                            " | ".join(
                                f"{al.icon} {al.title}" for al in a.alerts
                            )
                            if a.alerts
                            else "\U0001f7e2 All clear"
                        )
                        risk_rows.append(
                            {
                                "State": a.state,
                                "Risk": f"{a.overall_icon} {a.overall_risk}",
                                "Temp": f"{a.weather.get('mean_temperature', 0):.1f}",
                                "Rain": f"{a.weather.get('total_precipitation', 0):.0f}",
                                "Alerts": alerts_str,
                            }
                        )
                    st.dataframe(
                        pd.DataFrame(risk_rows), width="stretch", hide_index=True
                    )
            except Exception as exc:
                st.warning(f"Risk assessment unavailable: {exc}")

        numeric_df = df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] >= 2:
            with st.expander("Feature Correlation Heatmap"):
                corr = numeric_df.corr()
                fig_corr, ax_corr = plt.subplots(figsize=(12, 8))
                sns.heatmap(
                    corr,
                    annot=True,
                    fmt=".2f",
                    cmap="YlGn",
                    ax=ax_corr,
                    linewidths=0.5,
                    cbar_kws={"shrink": 0.8},
                )
                ax_corr.set_title(
                    "Feature Correlations", fontsize=14, pad=12
                )
                plt.tight_layout()
                st.pyplot(fig_corr)
                plt.close("all")

        with st.expander("Raw Data Preview"):
            st.dataframe(df.head(200), width="stretch", hide_index=True)
            st.caption(f"Showing {min(200, len(df))} of {len(df)} rows")


# =====================  TAB 4 — MODEL INFO  ==============================
with tab_info:
    st.markdown("#### Model Performance & Metadata")

    if METRICS_OK and metrics:
        st.markdown(
            f"##### Evaluation Metrics "
            f"*({metrics['n_samples']:,} records held out from training)*"
        )
        st.caption(
            "Overall R\u00b2 is high mainly because crops differ widely in yield. "
            "The per-crop R\u00b2 below shows how well the model separates good "
            "and poor yields of the same crop."
        )
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("RMSE", f"{metrics['rmse']:.2f} q/ha")
        mc2.metric("R\u00b2 Score", f"{metrics['r2']:.4f}")
        mc3.metric("MAE", f"{metrics['mae']:.2f} q/ha")
        mc4.metric("MAPE", f"{metrics['mape']:.1f}%")

        per_crop_data = metrics.get("per_crop", {})
        if per_crop_data:
            st.markdown("##### Per-Crop Metrics")
            crop_rows = [
                {
                    "Crop": pretty(cn),
                    "N": cm["n"],
                    "RMSE": f"{cm['rmse']:.2f}",
                    "MAE": f"{cm['mae']:.2f}",
                    "R\u00b2": f"{cm['r2']:.4f}",
                }
                for cn, cm in per_crop_data.items()
            ]
            st.dataframe(
                pd.DataFrame(crop_rows), width="stretch", hide_index=True
            )

        col_sc, col_re = st.columns(2)
        with col_sc:
            st.markdown("##### Predicted vs Actual")
            shown = pd.DataFrame({k: metrics[k] for k in ("y_true", "y_pred")})
            shown = shown.sample(min(MAX_POINTS, len(shown)), random_state=0)
            fig_pvsa = go.Figure()
            fig_pvsa.add_trace(
                go.Scatter(
                    x=shown["y_true"],
                    y=shown["y_pred"],
                    mode="markers",
                    marker=dict(
                        color=shown["y_pred"] - shown["y_true"],
                        colorscale=["#b5472f", "#e6d9ae", "#2f7d4f"],
                        size=5,
                        opacity=0.6,
                        colorbar=dict(title="Residual"),
                    ),
                    name="Predictions",
                )
            )
            all_vals = metrics["y_true"] + metrics["y_pred"]
            v_min, v_max = min(all_vals), max(all_vals)
            margin = (v_max - v_min) * 0.05
            fig_pvsa.add_trace(
                go.Scatter(
                    x=[v_min - margin, v_max + margin],
                    y=[v_min - margin, v_max + margin],
                    mode="lines",
                    line=dict(
                        color="#c77700", dash="dash", width=1.5
                    ),
                    name="Perfect fit",
                )
            )
            fig_pvsa.update_layout(
                height=380,
                margin=dict(l=10, r=10, t=30, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={
                    "family": "Anek Latin, sans-serif",
                    "color": "#14301f",
                },
                xaxis=dict(gridcolor="#d3dfcf", title="Actual (q/ha)"),
                yaxis=dict(
                    gridcolor="#d3dfcf", title="Predicted (q/ha)"
                ),
                legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.12),
            )
            st.plotly_chart(fig_pvsa, width="stretch")
            st.caption(f"A random {len(shown):,} of the held-out records.")

        with col_re:
            st.markdown("##### Residual Distribution")
            residuals = np.array(metrics["y_pred"]) - np.array(
                metrics["y_true"]
            )
            counts, edges = np.histogram(residuals, bins=50)
            fig_resid = px.bar(
                x=(edges[:-1] + edges[1:]) / 2,
                y=counts,
                color_discrete_sequence=["#2f7d4f"],
                opacity=0.8,
            )
            fig_resid.add_vline(
                x=0,
                line_dash="dash",
                line_color="#c77700",
                line_width=1.5,
            )
            fig_resid.update_layout(
                height=380,
                margin=dict(l=10, r=10, t=30, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={
                    "family": "Anek Latin, sans-serif",
                    "color": "#14301f",
                },
                xaxis=dict(
                    gridcolor="#d3dfcf", title="Residual (q/ha)"
                ),
                yaxis=dict(gridcolor="#d3dfcf", title="Count"),
                bargap=0.05,
                showlegend=False,
            )
            st.plotly_chart(fig_resid, width="stretch")
    else:
        st.info(
            "Evaluation metrics not available on this deployment. "
            "Run locally with the dataset to compute metrics."
        )

    st.divider()
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.metric("Model", "XGBRegressor v5.0")
    with col_b:
        if HAS_XGB:
            st.metric("XGBoost", xgb.__version__)
    with col_c:
        if HAS_SHAP:
            st.metric("SHAP", shap.__version__)

    with st.expander("Data Sources"):
        st.markdown(
            """
            | Feature | Source | License |
            |---------|--------|---------|
            | Crop yields | Directorate of Economics and Statistics, via [India Data Portal](https://ckandev.indiadataportal.com/dataset/area-production-yield-apy) (1997\u20132022) | ODC-By |
            | Historical weather | NASA POWER API (growing-season averages per state) | Public Domain |
            | Seasonal forecast | Open-Meteo Seasonal Forecast (ECMWF SEAS5) | CC-BY 4.0 |
            | Irrigation | Agriculture Census 2015-16 | Govt. of India |
            | NPK Fertilizer | Dept. of Fertilizers, MoCF | Govt. of India |

            **Attribution:** Forecast data by
            [Open-Meteo.com](https://open-meteo.com/) (CC-BY 4.0)
            """
        )

    with st.expander("Feature Schema"):
        if schema:
            rows = []
            for col in feature_cols:
                is_wx = col in WEATHER_FEATURES
                is_irr = col == IRRIGATION_FEATURE
                is_fert = col == FERTILIZER_FEATURE
                rows.append(
                    {
                        "Feature": col,
                        "Display": friendly_name(col),
                        "Type": (
                            "categorical"
                            if col in cat_cols
                            else "weather"
                            if is_wx
                            else "irrigation"
                            if is_irr
                            else "fertilizer"
                            if is_fert
                            else "numerical"
                        ),
                        "Source": (
                            "NASA POWER / Open-Meteo"
                            if is_wx
                            else "Agri Census / user"
                            if is_irr
                            else "Dept. Fertilizers / user"
                            if is_fert
                            else "Dataset"
                        ),
                    }
                )
            st.dataframe(
                pd.DataFrame(rows), width="stretch", hide_index=True
            )

    with st.expander("Model File Inventory"):
        if MODELS_DIR.exists():
            file_data = [
                {
                    "File": f.name,
                    "Size (KB)": f"{f.stat().st_size / 1024:,.1f}",
                    "Format": f.suffix or "(none)",
                }
                for f in sorted(MODELS_DIR.iterdir())
                if f.is_file() and f.name != ".gitkeep"
            ]
            if file_data:
                st.dataframe(
                    pd.DataFrame(file_data), width="stretch", hide_index=True
                )

    with st.expander("Model Configuration"):
        if booster is not None:
            try:
                st.json(json_lib.loads(booster.save_config()))
            except Exception:
                st.info("Could not extract config.")


# =========================================================================
#  SECTION 8 — Footer
# =========================================================================

st.divider()
st.caption(
    "Crop Yield Prediction v5.0.0 \u00b7 214K district-level records "
    "\u00b7 Historical: NASA POWER \u00b7 Forecast: Open-Meteo (CC-BY 4.0) "
    "\u00b7 Inputs: Irrigation + NPK (overridable) "
    "\u00b7 Built with Streamlit, XGBoost, SHAP"
)