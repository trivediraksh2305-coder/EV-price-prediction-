
import os
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ============================================================
# EV PRICE PREDICTION + POWER BI STYLE DASHBOARD
# Dataset: ev_cars_clean.csv
# ============================================================

st.set_page_config(
    page_title="EV Price Prediction",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "ev_cars_clean.csv"

# ------------------------------------------------------------
# GLOBAL STYLE
# ------------------------------------------------------------
st.markdown("""
<style>
/* ---------- APP ---------- */
.stApp {
    background: #f4f7f8;
    color: #102a43;
}

.block-container {
    padding-top: 3.2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

/* ---------- SIDEBAR ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #073b4c 0%, #075c55 100%);
}

section[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

.sidebar-title {
    text-align: center;
    padding: 12px 0 20px 0;
}

.sidebar-icon {
    font-size: 46px;
    line-height: 1;
}

.sidebar-title h1 {
    font-size: 25px;
    margin: 8px 0 3px 0;
    color: white !important;
}

.sidebar-title p {
    font-size: 12px;
    color: #cce8e5 !important;
    margin: 0;
}

.side-line {
    height: 1px;
    background: rgba(255,255,255,.22);
    margin: 18px 0;
}

.side-info {
    background: rgba(255,255,255,.08);
    border-radius: 12px;
    padding: 13px;
    font-size: 12px;
    line-height: 1.8;
}

/* ---------- HEADINGS ---------- */
/* Keep the main title below Streamlit's top toolbar */
[data-testid="stAppViewContainer"] .main .block-container {
    padding-top: 3.4rem !important;
}

[data-testid="stHeader"] {
    background: rgba(0,0,0,0) !important;
}

.page-title {
    font-size: 36px;
    font-weight: 800;
    color: #064e3b;
    margin: 0;
}

.page-subtitle {
    font-size: 15px;
    color: #486581;
    margin-top: 4px;
}

.section-title {
    border-left: 5px solid #16a34a;
    padding-left: 11px;
    color: #073b5c;
    font-size: 21px;
    font-weight: 800;
    margin: 25px 0 17px 0;
}

/* ---------- STREAMLIT INPUTS: FORCE DARK TEXT ---------- */
div[data-baseweb="select"] > div {
    background: #ffffff !important;
    border: 1px solid #b8d9e8 !important;
    border-radius: 9px !important;
    min-height: 43px !important;
}

div[data-baseweb="select"] * {
    color: #102a43 !important;
}

div[data-baseweb="select"] input {
    color: #111827 !important;
    -webkit-text-fill-color: #111827 !important;
}

div[data-baseweb="select"] input::placeholder {
    color: #78909c !important;
    -webkit-text-fill-color: #78909c !important;
}

.stTextInput input,
.stNumberInput input,
.stDateInput input {
    background: #ffffff !important;
    color: #111827 !important;
    -webkit-text-fill-color: #111827 !important;
    border: 1px solid #b8d9e8 !important;
    border-radius: 9px !important;
}

.stTextInput input::placeholder,
.stNumberInput input::placeholder {
    color: #78909c !important;
    -webkit-text-fill-color: #78909c !important;
}

.stNumberInput button {
    background: #073b4c !important;
    color: white !important;
    border-color: #073b4c !important;
}

.stNumberInput button:hover {
    background: #0b5368 !important;
}

label[data-testid="stWidgetLabel"] p {
    color: #073b5c !important;
    font-weight: 700 !important;
    font-size: 12px !important;
}

/* Dropdown popup */
div[role="listbox"] {
    background: white !important;
}

div[role="option"] {
    color: #102a43 !important;
    background: white !important;
}

div[role="option"]:hover {
    background: #eaf7ee !important;
}

/* ---------- BUTTON ---------- */
.stButton > button {
    width: 100%;
    border: 0;
    border-radius: 10px;
    min-height: 48px;
    background: linear-gradient(90deg, #0f766e, #16a34a);
    color: white !important;
    font-size: 16px;
    font-weight: 800;
    box-shadow: 0 7px 20px rgba(22,163,74,.20);
}

.stButton > button:hover {
    color: white !important;
    transform: translateY(-1px);
}

/* ---------- PRICE CARD ---------- */
.price-card {
    margin-top: 22px;
    padding: 30px;
    border-radius: 20px;
    background: linear-gradient(105deg, #0f766e 0%, #16a34a 100%);
    color: white;
    text-align: center;
    box-shadow: 0 16px 32px rgba(22,163,74,.24);
}

.price-label {
    font-size: 14px;
    letter-spacing: .8px;
    font-weight: 700;
    opacity: .95;
}

.price-value {
    font-size: 46px;
    line-height: 1.15;
    font-weight: 900;
    margin: 8px 0;
}

.price-range {
    font-size: 14px;
    font-weight: 600;
}

/* ---------- COMPARISON CARDS ---------- */
.compare-card {
    background: white;
    border-radius: 14px;
    border: 1px solid #d9e7ec;
    padding: 20px;
    min-height: 130px;
    box-shadow: 0 4px 14px rgba(16,42,67,.06);
}

.compare-card.green {
    border-left: 5px solid #18c66b;
}

.compare-label {
    font-size: 11px;
    font-weight: 800;
    color: #627d98;
    text-transform: uppercase;
    letter-spacing: .7px;
}

.compare-value {
    font-size: 27px;
    font-weight: 850;
    color: #102a43;
    margin-top: 8px;
}

.compare-delta {
    font-size: 12px;
    font-weight: 700;
    color: #0c9b5c;
    margin-top: 5px;
}

/* ---------- KPI CARDS ---------- */
.kpi {
    background: white;
    border: 1px solid #cde3d3;
    border-radius: 15px;
    padding: 18px 20px;
    min-height: 112px;
    box-shadow: 0 4px 14px rgba(16,42,67,.06);
}

.kpi-title {
    font-size: 11px;
    color: #627d98;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: .6px;
}

.kpi-value {
    color: #073b5c;
    font-size: 28px;
    font-weight: 900;
    margin-top: 8px;
}

.kpi-note {
    color: #18a968;
    font-size: 11px;
    font-weight: 700;
}

/* ---------- DASHBOARD HEADER ---------- */
.dashboard-header {
    background: white;
    border-radius: 16px;
    padding: 20px 24px;
    border: 1px solid #cde3d3;
    box-shadow: 0 4px 14px rgba(22,101,52,.08);
    margin-bottom: 15px;
}

.filter-box {
    background: white;
    border: 1px solid #cde3d3;
    border-radius: 14px;
    padding: 14px 18px 4px 18px;
    margin-bottom: 18px;
}

.chart-box { border: 1px solid #b7dec4 !important;
    background: white;
    border: 1px solid #cde3d3;
    border-radius: 15px;
    padding: 5px 8px 0 8px;
    box-shadow: 0 4px 14px rgba(22,101,52,.08);
    overflow: hidden;
}

/* Hide Streamlit dataframe index/header where possible */
div[data-testid="stDataFrame"] {
    border-radius: 10px;
}

/* Mobile */
@media (max-width: 900px) {
    .page-title { font-size: 29px; }
    .price-value { font-size: 37px; }
}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------
@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        st.error("ev_cars_clean.csv was not found beside app.py.")
        st.stop()

    data = pd.read_csv(DATA_PATH)

    numeric_cols = [
        "model_year",
        "battery_kwh",
        "range_km",
        "top_speed_kmh",
        "accel_0_100_kmh_s",
        "price_usd",
    ]

    for col in numeric_cols:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=["price_usd"]).copy()
    return data


df = load_data()

# ------------------------------------------------------------
# MODEL LOADING
# ------------------------------------------------------------
# Put your trained model beside app.py.
# Preferred names:
#   catboost_model.pkl
#   catboost_model.joblib
#   catboost_model.cbm
#   model.pkl
#   model.joblib
#
# The app also has a fallback CatBoost model so the dashboard/app
# can still run if the saved model has not been copied yet.
# ------------------------------------------------------------
@st.cache_resource
def load_model():
    """
    Load a real trained estimator.

    Important:
    A .pkl/.joblib file must contain an object with .predict().
    If a file contains a numpy array (the error shown in the app),
    it is NOT a trained estimator and cannot be used directly for
    prediction. The loader therefore skips invalid objects and uses
    the built-in CatBoost fallback so the application remains usable.
    """

    possible = [
        "catboost_model.pkl",
        "catboost_model.joblib",
        "catboost_model.cbm",
        "model.pkl",
        "model.joblib",
        "ev_price_model.pkl",
        "ev_price_model.joblib",
    ]

    def find_predictor(obj):
        # Direct estimator / pipeline
        if hasattr(obj, "predict") and callable(obj.predict):
            return obj

        # Common dictionary formats: {"model": model}, {"estimator": model}, etc.
        if isinstance(obj, dict):
            for key in ["model", "estimator", "regressor", "best_model", "pipeline", "trained_model"]:
                candidate = obj.get(key)
                if hasattr(candidate, "predict") and callable(candidate.predict):
                    return candidate

            for candidate in obj.values():
                if hasattr(candidate, "predict") and callable(candidate.predict):
                    return candidate

        # Common tuple/list formats: (model, metadata), [model, scaler, ...]
        if isinstance(obj, (tuple, list)):
            for candidate in obj:
                if hasattr(candidate, "predict") and callable(candidate.predict):
                    return candidate

        return None

    invalid_files = []

    for name in possible:
        path = BASE_DIR / name
        if not path.exists():
            continue

        try:
            if path.suffix == ".cbm":
                from catboost import CatBoostRegressor
                estimator = CatBoostRegressor()
                estimator.load_model(str(path))
                return estimator, name

            if path.suffix == ".joblib":
                obj = joblib.load(path)
            else:
                with open(path, "rb") as f:
                    obj = pickle.load(f)

            estimator = find_predictor(obj)

            if estimator is not None:
                return estimator, name

            invalid_files.append(f"{name} ({type(obj).__name__})")

        except Exception as e:
            invalid_files.append(f"{name} (load error: {e})")

    # Fallback: train a small CatBoost model using the same raw
    # columns used by this app. This is only used when no valid
    # estimator was saved beside app.py.
    try:
        from catboost import CatBoostRegressor

        model_features = [
            "brand",
            "model",
            "model_year",
            "body_type",
            "battery_kwh",
            "range_km",
            "top_speed_kmh",
            "accel_0_100_kmh_s",
            "drivetrain",
            "market_region",
        ]

        train = df.dropna(subset=model_features + ["price_usd"]).copy()

        cat_features = [
            "brand",
            "model",
            "body_type",
            "drivetrain",
            "market_region",
        ]

        estimator = CatBoostRegressor(
            iterations=500,
            depth=7,
            learning_rate=0.05,
            loss_function="RMSE",
            verbose=False,
            random_seed=42,
        )

        estimator.fit(
            train[model_features],
            train["price_usd"],
            cat_features=cat_features,
        )

        return estimator, "CatBoost fallback"

    except Exception:
        return None, "No valid model"



model, model_name = load_model()


# ------------------------------------------------------------
# REAL-WORLD EV MODEL CATALOG
# ------------------------------------------------------------
# The dataset contains a limited number of models.  The prediction UI,
# however, should not be restricted to only those rows.  This catalog adds
# commonly available real-world EV models for every brand in the dataset.
# Dataset models are always kept as well.
REAL_WORLD_EV_MODELS = {
    "Audi": ["Q4 e-tron", "Q8 e-tron", "e-tron GT", "Q6 e-tron", "A6 e-tron", "A6 Sportback e-tron", "S6 Sportback e-tron", "Q4 Sportback e-tron"],
    "BMW": ["i4", "i5", "i7", "iX", "iX1", "iX2", "iX3", "iX4", "i3", "iX M60"],
    "BYD": ["Atto 3", "Dolphin", "Han EV", "Seal", "Seal U", "Sealion 7", "Tang EV", "Dolphin Surf", "Seagull", "Atto 2", "Atto 3"],
    "Buick": ["Electra E4", "Electra E5", "Electra GS", "Electra-LT"],
    "Cadillac": ["Celestiq", "Lyriq", "Optiq", "Vistiq", "Escalade IQ"],
    "Chevrolet": ["Blazer EV", "Bolt EUV", "Bolt EV", "Equinox EV", "Silverado EV", "Spark EV"],
    "Citroen": ["e-C4", "e-C4 X", "e-C3", "e-Berlingo", "e-SpaceTourer"],
    "Cupra": ["Born", "Tavascan", "Raval"],
    "DS": ["DS 3 E-Tense", "DS 4 E-Tense", "DS 7 E-Tense", "DS 8"],
    "Fiat": ["500e", "600e", "Grande Panda Electric", "E-Ulysse", "Topolino"],
    "Fisker": ["Ocean", "Pear", "Ronin"],
    "Ford": ["E-Transit", "F-150 Lightning", "Mustang Mach-E", "Explorer Electric", "Capri"],
    "GMC": ["Hummer EV Pickup", "Hummer EV SUV", "Sierra EV", "Yukon EV"],
    "Genesis": ["Electrified G80", "Electrified GV70", "GV60", "GV90"],
    "Honda": ["Prologue", "e:Ny1", "N-VAN e:", "0 Series SUV"],
    "Hyundai": ["Ioniq 5", "Ioniq 6", "Kona Electric", "Inster", "Ioniq 9", "Ioniq 5 N"],
    "Jaguar": ["I-Pace", "I-Pace Black"],
    "Kia": ["EV3", "EV4", "EV5", "EV6", "EV9", "Niro EV", "Soul EV", "PV5"],
    "Lotus": ["Eletre", "Emeya", "Evija"],
    "Lucid": ["Air", "Gravity", "Air Pure", "Air Touring", "Air Grand Touring", "Air Sapphire"],
    "MG": ["MG4", "ZS EV", "Marvel R", "Cyberster", "MGS5 EV", "IM5", "IM6"],
    "Maserati": ["GranTurismo Folgore", "Grecale Folgore", "GranCabrio Folgore"],
    "Mazda": ["MX-30", "6e", "EZ-6"],
    "Mercedes-Benz": ["EQA", "EQB", "EQE", "EQS", "EQS SUV", "EQE SUV", "CLA Electric", "G-Class Electric", "EQT", "eSprinter", "eVito"],
    "Mini": ["Cooper Electric", "Cooper SE", "Aceman", "Countryman Electric"],
    "NIO": ["ES6", "ES7", "ES8", "ET5", "ET5 Touring", "ET7", "EL6", "EL7", "EL8", "EC6", "EC7"],
    "Nissan": ["Ariya", "Leaf", "Micra EV"],
    "Opel": ["Corsa Electric", "Mokka Electric", "Astra Electric", "Astra Electric Sports Tourer", "Combo Electric", "Zafira Electric", "Grandland Electric"],
    "Ora": ["03", "Funky Cat", "07"],
    "Peugeot": ["e-2008", "e-208", "e-308", "e-3008", "e-5008", "e-Rifter", "e-Partner", "e-Traveller"],
    "Polestar": ["2", "3", "4", "5"],
    "Porsche": ["Macan Electric", "Taycan", "Taycan Cross Turismo", "Taycan Sport Turismo", "Cayenne Electric"],
    "Renault": ["5 E-Tech", "Megane E-Tech", "Zoe", "Scenic E-Tech", "Kangoo E-Tech", "Twingo E-Tech"],
    "Rivian": ["R1S", "R1T", "R2", "R3", "R3X"],
    "Rolls-Royce": ["Spectre", "Spectre Black Badge"],
    "Skoda": ["Enyaq", "Enyaq Coupe", "Elroq", "Epiq"],
    "Smart": ["#1", "#3", "#5"],
    "Subaru": ["Solterra", "Trailseeker"],
    "Tesla": ["Model 3", "Model S", "Model X", "Model Y", "Cybertruck", "Cybercab", "Roadster"],
    "Toyota": ["bZ4X", "C-HR+", "Urban Cruiser EV", "bZ3", "bZ3X"],
    "VinFast": ["VF 3", "VF 6", "VF 7", "VF 8", "VF 9", "VF Wild"],
    "Volkswagen": ["ID.3", "ID.4", "ID.5", "ID.7", "ID.Buzz", "ID.7 Tourer", "ID. Buzz Cargo", "ID. Polo"],
    "Volvo": ["C40 Recharge", "EX30", "EX40", "EX90", "EC40", "ES90", "EM90"],
    "XPeng": ["G6", "G9", "P7", "P7+", "X9", "P5", "G3i"],
    "Zeekr": ["001", "007", "009", "X", "7X", "Mix"],
}

# Common drivetrain choices by model family.  If a model is not listed,
# the app uses the drivetrain values available for that brand in the dataset.
MODEL_DRIVETRAINS = {
    "Kia": {
        "EV3": ["FWD", "AWD"], "EV4": ["FWD"], "EV5": ["FWD", "AWD"],
        "EV6": ["RWD", "AWD"], "EV9": ["RWD", "AWD"], "Niro EV": ["FWD"], "Soul EV": ["FWD"]
    },
    "Tesla": {
        "Model 3": ["RWD", "AWD"], "Model S": ["AWD"], "Model X": ["AWD"],
        "Model Y": ["RWD", "AWD"], "Cybertruck": ["RWD", "AWD"], "Roadster": ["AWD"]
    },
    "BMW": {
        "i4": ["RWD", "AWD"], "i5": ["RWD", "AWD"], "i7": ["RWD", "AWD"],
        "iX": ["AWD"], "iX1": ["FWD", "AWD"], "iX2": ["FWD", "AWD"], "iX3": ["RWD", "AWD"]
    },
    "Porsche": {
        "Macan Electric": ["RWD", "AWD"], "Taycan": ["RWD", "AWD"],
        "Taycan Cross Turismo": ["AWD"], "Taycan Sport Turismo": ["RWD", "AWD"], "Cayenne Electric": ["AWD"]
    },
    "Mercedes-Benz": {
        "EQA": ["FWD", "AWD"], "EQB": ["FWD", "AWD"], "EQE": ["RWD", "AWD"],
        "EQS": ["RWD", "AWD"], "EQS SUV": ["RWD", "AWD"], "EQE SUV": ["RWD", "AWD"],
        "CLA Electric": ["RWD", "AWD"], "G-Class Electric": ["AWD"]
    },
}


def model_body_type(brand, model_name):
    """Infer a hidden body type for models outside the 353-row dataset."""
    rows = df[(df["brand"] == brand) & (df["model"] == model_name)]
    if len(rows) and rows["body_type"].notna().any():
        return rows["body_type"].dropna().mode().iloc[0]

    name = model_name.lower()
    if any(x in name for x in ["truck", "r1t", "f-150", "silverado"]):
        return "Truck"
    if any(x in name for x in ["van", "transit", "vito", "sprinter", "e-berlingo", "e-rifter", "e-traveller", "kango"]):
        return "Van"
    if any(x in name for x in ["suv", "q4", "q8", "q6", "eqb", "eqs suv", "eqe suv", "ioniq 5", "ioniq 9", "ev9", "ev5", "ev6", "eletre", "gravity", "ex30", "ex90", "solterra", "bZ4X".lower()]):
        return "SUV"
    if any(x in name for x in ["taycan", "gran turismo", "turb"]):
        return "Sedan"
    return "Sedan"

# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------
def money(value):
    if pd.isna(value):
        return "$0"
    return f"${value:,.0f}"


def clean_prediction(pred):
    try:
        return max(0.0, float(np.asarray(pred).reshape(-1)[0]))
    except Exception:
        return max(0.0, float(pred))


def predict_price(input_df):
    if model is None:
        return None

    if not hasattr(model, "predict") or not callable(model.predict):
        raise TypeError(
            f"Loaded model object is {type(model).__name__}, not a prediction model. "
            "A trained .pkl/.joblib file must contain an estimator with .predict()."
        )

    # First try the DataFrame because CatBoost and sklearn pipelines
    # can use the original feature names.
    try:
        pred = model.predict(input_df)
        return clean_prediction(pred)
    except Exception as first_error:
        # Some saved estimators expect a NumPy matrix.
        try:
            pred = model.predict(input_df.values)
            return clean_prediction(pred)
        except Exception:
            raise RuntimeError(
                "The saved model is valid, but its expected input features do not "
                "match this app's prediction inputs."
            ) from first_error


def powerbi_layout(fig, height=330):
    fig.update_layout(
        height=height,
        margin=dict(l=75, r=30, t=55, b=65),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(
            family="Arial",
            color="#203040",
            size=12,
        ),
        title_font=dict(
            family="Arial",
            size=16,
            color="#073b5c",
        ),
        legend=dict(
            bgcolor="rgba(255,255,255,0.8)",
            font=dict(color="#203040"),
        ),
        hoverlabel=dict(
            bgcolor="white",
            font_size=12,
            font_family="Arial",
            font_color="#102a43",
        ),
    )

    fig.update_xaxes(
        showgrid=False,
        linecolor="#ccd6dd",
        tickfont=dict(color="#34495e", size=11),
        title_font=dict(color="#203040", size=12),
        automargin=True,
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="#edf1f3",
        gridwidth=1,
        zeroline=False,
        linecolor="#ccd6dd",
        tickfont=dict(color="#34495e", size=11),
        title_font=dict(color="#203040", size=12),
        automargin=True,
    )

    return fig


# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div class="sidebar-title">
        <div class="sidebar-icon">⚡</div>
        <h1>EV Predictor</h1>
        <p>AI-Powered Price Engine</p>
    </div>
    <div class="side-line"></div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "NAVIGATION",
        ["🔮 Prediction", "📊 Dashboard"],
        label_visibility="visible",
    )

    st.markdown('<div class="side-line"></div>', unsafe_allow_html=True)


# ============================================================
# PREDICTION PAGE
# ============================================================
if page == "🔮 Prediction":

    st.markdown(
        '<div class="page-title">⚡ EV Price Prediction</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="page-subtitle">Estimate electric vehicle prices using AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">Vehicle Specifications</div>',
        unsafe_allow_html=True
    )

    # IMPORTANT:
    # These are the exact predictor columns in ev_cars_clean.csv.
    # Price is the target and is NOT entered by the user.
    #
    # All text is forced dark by CSS so values are clearly visible.

    c1, c2, c3 = st.columns(3)

    with c1:
        brand = st.selectbox(
            "🏷️ BRAND",
            sorted(df["brand"].dropna().unique()),
            key="pred_brand",
        )

        # Build a real-world model dropdown for EVERY brand.
        # Dataset models are preserved and the expanded catalog adds models
        # that may not exist in the 353-row training dataset.
        brand_rows = df[df["brand"] == brand].copy()
        dataset_models = set(brand_rows["model"].dropna().astype(str).str.strip())
        catalog_models = set(REAL_WORLD_EV_MODELS.get(brand, []))
        all_models = sorted(dataset_models | catalog_models, key=lambda x: x.lower())

        # Add known drivetrain variants for every brand.  For models without a
        # specific variant list, the base model remains available and the
        # separate DRIVETRAIN dropdown can be used.
        model_options = set(all_models)
        dataset_drives = {}
        for _, r in brand_rows[["model", "drivetrain"]].dropna().drop_duplicates().iterrows():
            dataset_drives.setdefault(str(r["model"]).strip(), set()).add(str(r["drivetrain"]).strip().upper())

        for model_name in all_models:
            drives = set(MODEL_DRIVETRAINS.get(brand, {}).get(model_name, []))
            drives.update(dataset_drives.get(model_name, set()))
            for drive in drives:
                model_options.add(f"{model_name} {drive}")

        model_options = sorted(model_options, key=lambda x: x.lower())

        selected_model_display = st.selectbox(
            "🚗 MODEL",
            model_options,
            index=None,
            placeholder="Select any real-world EV model...",
            key="pred_model",
        )

        # Convert a rich display name such as "Tesla Model 3 RWD" or
        # "BMW i4 eDrive40" to the closest model name used by the dataset.
        # This makes the same logic work for every brand, not Tesla only.
        if selected_model_display is None:
            selected_model = ""
        else:
            display_model = str(selected_model_display).strip()
            dataset_model_list = sorted(
                dataset_models,
                key=len,
                reverse=True,
            )
            selected_model = display_model

            # Longest-prefix match: "Model 3 RWD" -> "Model 3",
            # "EV6 AWD" -> "EV6", "i4 eDrive40" -> "i4".
            for base_model in dataset_model_list:
                if display_model.lower() == base_model.lower():
                    selected_model = base_model
                    break
                if display_model.lower().startswith(base_model.lower() + " "):
                    selected_model = base_model
                    break

            # If it is a catalog-only model, remove only a drivetrain suffix.
            if selected_model == display_model:
                for suffix in [" AWD", " RWD", " FWD", " 4WD", " 4MATIC"]:
                    if display_model.upper().endswith(suffix):
                        selected_model = display_model[:-len(suffix)].strip()
                        break

        drivetrain_options = sorted(df["drivetrain"].dropna().astype(str).str.upper().unique())
        drivetrain = st.selectbox(
            "⚙️ DRIVETRAIN",
            drivetrain_options,
            key="pred_drive",
        )

        # If the selected model explicitly contains a drivetrain suffix, use
        # that value automatically. This works for every brand.
        display_upper = str(selected_model_display or "").upper()
        for _drive in ["AWD", "RWD", "FWD", "4WD"]:
            if display_upper.endswith(" " + _drive):
                drivetrain = _drive
                break

    with c2:
        model_year = st.number_input(
            "🗓️ MODEL YEAR",
            min_value=int(df["model_year"].min()),
            max_value=int(df["model_year"].max()),
            value=int(df["model_year"].max()),
            step=1,
            key="pred_year",
        )

        battery = st.number_input(
            "🔋 BATTERY (KWH)",
            min_value=1.0,
            max_value=250.0,
            value=80.0,
            step=0.1,
            format="%.1f",
            key="pred_battery",
        )

        range_km = st.number_input(
            "🛣️ RANGE (KM)",
            min_value=1,
            max_value=1500,
            value=470,
            step=1,
            key="pred_range",
        )

    with c3:
        top_speed = st.number_input(
            "🏁 TOP SPEED (KM/H)",
            min_value=50,
            max_value=400,
            value=180,
            step=1,
            key="pred_speed",
        )

        acceleration = st.number_input(
            "⏱️ 0–100 KM/H (S)",
            min_value=1.0,
            max_value=30.0,
            value=5.6,
            step=0.1,
            format="%.1f",
            key="pred_accel",
        )

        market_region = st.selectbox(
            "🌎 MARKET REGION",
            sorted(df["market_region"].dropna().unique()),
            key="pred_region",
        )

    # Put prediction button below inputs.
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    predict_clicked = st.button(
        "⚡  PREDICT EV MARKET PRICE",
        use_container_width=True,
    )

    if predict_clicked:

        if not selected_model:
            st.warning("Please select or type an EV model first.")
            st.stop()

        # Body type is intentionally NOT shown to the user.
        # If the trained model needs it, infer it from the selected
        # brand/model record in the dataset.
        inferred_body_type = model_body_type(brand, selected_model)

        input_data = pd.DataFrame([{
            "brand": brand,
            "model": selected_model,
            "model_year": model_year,
            "body_type": inferred_body_type,
            "battery_kwh": battery,
            "range_km": range_km,
            "top_speed_kmh": top_speed,
            "accel_0_100_kmh_s": acceleration,
            "drivetrain": drivetrain,
            "market_region": market_region,
        }])

        try:
            try:
                prediction = predict_price(input_data)
            except Exception:
                # Some saved models were trained without body_type.
                # Retry using only the visible prediction features.
                input_without_body = input_data.drop(columns=["body_type"])
                prediction = predict_price(input_without_body)

            if prediction is None:
                st.error("No trained model was found.")
                st.info(
                    "Copy your trained model beside app.py using one of these names: "
                    "catboost_model.pkl, catboost_model.joblib, or catboost_model.cbm."
                )
                st.stop()

            # 10% display interval, matching the design requested.
            low = prediction * 0.90
            high = prediction * 1.10

            st.markdown(f"""
            <div class="price-card">
                <div class="price-label">ESTIMATED MARKET PRICE</div>
                <div class="price-value">{money(prediction)}</div>
                <div class="price-range">
                    Estimated range: {money(low)} — {money(high)} (±10%)
                </div>
            </div>
            """, unsafe_allow_html=True)

            # ------------------------------------------------
            # COMPARISON
            # ------------------------------------------------
            st.markdown(
                '<div class="section-title">How it compares</div>',
                unsafe_allow_html=True
            )

            segment = df[
                (df["brand"] == brand) &
                (df["market_region"] == market_region)
            ]

            if len(segment) == 0:
                segment = df[df["brand"] == brand]
            if len(segment) == 0:
                segment = df

            avg_segment = segment["price_usd"].mean()
            median_segment = segment["price_usd"].median()

            d1 = prediction - avg_segment
            d2 = prediction - median_segment

            d1_sign = "+" if d1 >= 0 else "-"
            d2_sign = "+" if d2 >= 0 else "-"

            a, b, c = st.columns(3)

            with a:
                st.markdown(f"""
                <div class="compare-card green">
                    <div class="compare-label">YOUR INPUT</div>
                    <div class="compare-value">{money(prediction)}</div>
                    <div class="compare-delta">Your estimate</div>
                </div>
                """, unsafe_allow_html=True)

            with b:
                st.markdown(f"""
                <div class="compare-card">
                    <div class="compare-label">AVERAGE {brand.upper()} ({market_region})</div>
                    <div class="compare-value">{money(avg_segment)}</div>
                    <div class="compare-delta">
                        {d1_sign}{money(abs(d1))} vs average
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with c:
                st.markdown(f"""
                <div class="compare-card">
                    <div class="compare-label">SEGMENT MEDIAN</div>
                    <div class="compare-value">{money(median_segment)}</div>
                    <div class="compare-delta">
                        {d2_sign}{money(abs(d2))} vs median
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # ------------------------------------------------
            # INPUT SUMMARY
            # ------------------------------------------------
            st.markdown(
                '<div class="section-title">Prediction input summary</div>',
                unsafe_allow_html=True
            )

            s1, s2, s3, s4 = st.columns(4)

            with s1:
                st.markdown(
                    f'<div class="kpi"><div class="kpi-title">Brand / Model</div>'
                    f'<div class="kpi-value" style="font-size:20px">{brand}</div>'
                    f'<div class="kpi-note">{selected_model}</div></div>',
                    unsafe_allow_html=True
                )

            with s2:
                st.markdown(
                    f'<div class="kpi"><div class="kpi-title">Battery</div>'
                    f'<div class="kpi-value">{battery:.1f}</div>'
                    f'<div class="kpi-note">kWh</div></div>',
                    unsafe_allow_html=True
                )

            with s3:
                st.markdown(
                    f'<div class="kpi"><div class="kpi-title">Range</div>'
                    f'<div class="kpi-value">{range_km:,}</div>'
                    f'<div class="kpi-note">km</div></div>',
                    unsafe_allow_html=True
                )

            with s4:
                st.markdown(
                    f'<div class="kpi"><div class="kpi-title">Performance</div>'
                    f'<div class="kpi-value">{acceleration:.1f}s</div>'
                    f'<div class="kpi-note">{top_speed} km/h top speed</div></div>',
                    unsafe_allow_html=True
                )

        except Exception as e:
            st.error("Prediction could not be generated.")
            st.code(str(e))
            st.warning(
                "Make sure the saved model was trained with the same feature names "
                "and preprocessing used by this app."
            )

# ============================================================
# DASHBOARD PAGE
# ============================================================
else:

    st.markdown("""
    <div class="dashboard-header">
        <div class="page-title">📊 EV Market Dashboard</div>
        <div class="page-subtitle">
            Interactive overview of electric car prices, manufacturers and market segments
        </div>
    </div>
    """, unsafe_allow_html=True)

    # --------------------------------------------------------
    # FILTER PANEL
    # --------------------------------------------------------
    st.markdown(
        '<div class="filter-box"><b style="color:#073b5c">FILTER PANEL</b></div>',
        unsafe_allow_html=True
    )

    f1, f2, f3, f4, f5 = st.columns(5)

    with f1:
        brand_filter = st.multiselect(
            "Brand",
            sorted(df["brand"].dropna().unique()),
            default=[],
        )

    with f2:
        year_filter = st.multiselect(
            "Model Year",
            sorted(df["model_year"].dropna().astype(int).unique()),
            default=[],
        )

    with f3:
        drive_filter = st.multiselect(
            "Drivetrain",
            sorted(df["drivetrain"].dropna().unique()),
            default=[],
        )

    with f4:
        region_filter = st.multiselect(
            "Market Region",
            sorted(df["market_region"].dropna().unique()),
            default=[],
        )

    with f5:
        price_band = st.selectbox(
            "Price View",
            ["All Prices", "Under $50K", "$50K–$100K", "Over $100K"],
            index=0,
        )

    filtered = df.copy()

    if brand_filter:
        filtered = filtered[filtered["brand"].isin(brand_filter)]

    if year_filter:
        filtered = filtered[filtered["model_year"].isin(year_filter)]

    if drive_filter:
        filtered = filtered[filtered["drivetrain"].isin(drive_filter)]

    if region_filter:
        filtered = filtered[filtered["market_region"].isin(region_filter)]

    if price_band == "Under $50K":
        filtered = filtered[filtered["price_usd"] < 50000]
    elif price_band == "$50K–$100K":
        filtered = filtered[(filtered["price_usd"] >= 50000) & (filtered["price_usd"] <= 100000)]
    elif price_band == "Over $100K":
        filtered = filtered[filtered["price_usd"] > 100000]

    # --------------------------------------------------------
    # KPI CARDS
    # --------------------------------------------------------
    total_evs = len(filtered)
    avg_price = filtered["price_usd"].mean() if total_evs else 0
    avg_battery = filtered["battery_kwh"].mean() if total_evs else 0
    avg_range = filtered["range_km"].mean() if total_evs else 0

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        st.markdown(f"""
        <div class="kpi">
            <div class="kpi-title">Total EVs</div>
            <div class="kpi-value">{total_evs:,}</div>
            <div class="kpi-note">Vehicles in selection</div>
        </div>
        """, unsafe_allow_html=True)

    with k2:
        st.markdown(f"""
        <div class="kpi">
            <div class="kpi-title">Average Price</div>
            <div class="kpi-value">{money(avg_price)}</div>
            <div class="kpi-note">Market average</div>
        </div>
        """, unsafe_allow_html=True)

    with k3:
        st.markdown(f"""
        <div class="kpi">
            <div class="kpi-title">Average Battery</div>
            <div class="kpi-value">{avg_battery:.1f}</div>
            <div class="kpi-note">kWh capacity</div>
        </div>
        """, unsafe_allow_html=True)

    with k4:
        st.markdown(f"""
        <div class="kpi">
            <div class="kpi-title">Average Range</div>
            <div class="kpi-value">{avg_range:,.0f}</div>
            <div class="kpi-note">km driving range</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    if filtered.empty:
        st.warning("No vehicles match the selected filters.")
        st.stop()

    # ========================================================
    # ROW 1
    # ========================================================
    left, right = st.columns(2)

    # 1. TOP 10 BRANDS BY AVERAGE PRICE
    with left:
        brand_price = (
            filtered.groupby("brand", as_index=False)["price_usd"]
            .mean()
            .sort_values("price_usd", ascending=False)
            .head(10)
            .sort_values("price_usd", ascending=True)
        )

        fig1 = px.bar(
            brand_price,
            x="price_usd",
            y="brand",
            orientation="h",
            text="price_usd",
            title="Top 10 Brands by Average Price",
            color_discrete_sequence=["#15803d"],
        )

        fig1.update_traces(
            texttemplate="$%{text:,.0f}",
            textposition="outside",
            cliponaxis=False,
        )

        fig1.update_xaxes(
            title_text="Average Price (USD)",
            tickprefix="$",
            tickformat=",",
        )
        fig1.update_yaxes(title_text="Brand")

        powerbi_layout(fig1, 370)
        st.plotly_chart(fig1, use_container_width=True, config={"displayModeBar": False})

    # 2. DRIVETRAIN DONUT
    with right:
        drive_counts = (
            filtered["drivetrain"]
            .value_counts()
            .rename_axis("drivetrain")
            .reset_index(name="count")
        )

        fig2 = px.pie(
            drive_counts,
            names="drivetrain",
            values="count",
            hole=0.58,
            title="EV Distribution by Drivetrain",
            color_discrete_sequence=["#14532d", "#15803d", "#4ade80", "#86efac"],
        )

        fig2.update_traces(
            textposition="outside",
            textinfo="label+percent",
            hovertemplate="<b>%{label}</b><br>Vehicles: %{value}<br>Share: %{percent}<extra></extra>",
        )

        powerbi_layout(fig2, 370)
        fig2.update_layout(
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.05,
                xanchor="center",
                x=0.5,
            ),
        )

        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

    # ========================================================
    # ROW 2
    # ========================================================
    left, right = st.columns(2)

    # 3. TOP 10 MODELS BY AVERAGE PRICE
    with left:
        model_price = (
            filtered.groupby("model", as_index=False)["price_usd"]
            .mean()
            .sort_values("price_usd", ascending=False)
            .head(10)
            .sort_values("price_usd", ascending=True)
        )

        fig3 = px.bar(
            model_price,
            x="price_usd",
            y="model",
            orientation="h",
            text="price_usd",
            title="Top 10 Models by Average Price",
            color_discrete_sequence=["#15803d"],
        )

        fig3.update_traces(
            texttemplate="$%{text:,.0f}",
            textposition="outside",
            cliponaxis=False,
        )
        fig3.update_xaxes(title_text="Average Price (USD)", tickprefix="$", tickformat=",")
        fig3.update_yaxes(title_text="Model")
        powerbi_layout(fig3, 370)
        st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})

    # 4. MARKET REGION PRICE
    with right:
        region_price = (
            filtered.groupby("market_region", as_index=False)["price_usd"]
            .mean()
            .sort_values("price_usd", ascending=False)
        )

        fig4 = px.bar(
            region_price,
            x="market_region",
            y="price_usd",
            text="price_usd",
            title="Average EV Price by Market Region",
            color_discrete_sequence=["#15803d"],
        )

        fig4.update_traces(
            texttemplate="$%{text:,.0f}",
            textposition="outside",
            cliponaxis=False,
        )

        fig4.update_xaxes(title_text="Market Region")
        fig4.update_yaxes(
            title_text="Average Price (USD)",
            tickprefix="$",
            tickformat=",",
        )

        powerbi_layout(fig4, 370)
        st.plotly_chart(fig4, use_container_width=True, config={"displayModeBar": False})

    # ========================================================
    # ROW 3 - MODEL YEAR TREND (LINE CHART RESTORED)
    # ========================================================
    st.markdown('<div class="section-title">EV Growth Trend</div>', unsafe_allow_html=True)
    year_count = (
        filtered.groupby("model_year")
        .size()
        .reset_index(name="vehicle_count")
        .sort_values("model_year")
    )

    fig5 = px.line(
        year_count,
        x="model_year",
        y="vehicle_count",
        markers=True,
        text="vehicle_count",
        title="Total EVs by Model Year",
    )
    fig5.update_traces(
        line_color="#15803d",
        marker_color="#15803d",
    )

    fig5.update_traces(
        textposition="top center",
        line_width=3,
        marker_size=8,
        hovertemplate="Year: %{x}<br>Vehicles: %{y}<extra></extra>",
    )

    fig5.update_xaxes(
        title_text="Model Year",
        dtick=1,
    )

    fig5.update_yaxes(
        title_text="Number of EVs",
        tickformat=",",
    )

    powerbi_layout(fig5, 380)
    st.plotly_chart(fig5, use_container_width=True, config={"displayModeBar": False})

    # --------------------------------------------------------
    # FOOTER
    # --------------------------------------------------------
    st.markdown("""
    <div style="
        text-align:center;
        color:#78909c;
        font-size:11px;
        padding:15px 0 5px 0;
    ">
        EV Market Analysis • Interactive Streamlit Dashboard
    </div>
    """, unsafe_allow_html=True)
