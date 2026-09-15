# train.py
import numpy as np
import pandas as pd
import joblib
import json
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

# ---------- 1. Load ----------
df = pd.read_csv("ev_cars_clean.csv")

# ---------- 2. Log-transform target (KEY for luxury cars) ----------
df["log_price"] = np.log(df["price_usd"])
y = df["log_price"]

X = df.drop(columns=["price_usd", "log_price"])

# ---------- 3. Split BEFORE encoding (prevent leakage) ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

cat_cols = ["brand", "model", "body_type", "drivetrain", "market_region"]
num_cols = ["model_year", "battery_kwh", "range_km",
            "top_speed_kmh", "accel_0_100_kmh_s"]

preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ("num", StandardScaler(), num_cols),
])

# ---------- 4. Define models ----------
models = {
    "RandomForest": RandomForestRegressor(
        n_estimators=500, max_depth=None, min_samples_leaf=2,
        random_state=42, n_jobs=-1
    ),
    "GradientBoosting": GradientBoostingRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=4, random_state=42
    ),
    "XGBoost": XGBRegressor(
        n_estimators=800, learning_rate=0.03, max_depth=5,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=1.0,
        random_state=42, n_jobs=-1
    ),
    "CatBoost": CatBoostRegressor(
        iterations=1000, learning_rate=0.03, depth=6,
        l2_leaf_reg=3, verbose=0, random_state=42
    ),
}

# ---------- 5. Train + evaluate ----------
results = {}
best_model, best_r2 = None, -np.inf
best_name = None

for name, model in models.items():
    pipe = Pipeline([("prep", preprocess), ("model", model)])
    pipe.fit(X_train, y_train)
    y_pred_log = pipe.predict(X_test)

    # Metrics in log space
    r2_log = r2_score(y_test, y_pred_log)
    mae_log = mean_absolute_error(y_test, y_pred_log)
    rmse_log = np.sqrt(mean_squared_error(y_test, y_pred_log))

    # Metrics in dollars (convert back)
    y_true_usd = np.exp(y_test)
    y_pred_usd = np.exp(y_pred_log)
    r2_usd = r2_score(y_true_usd, y_pred_usd)
    mae_usd = mean_absolute_error(y_true_usd, y_pred_usd)
    rmse_usd = np.sqrt(mean_squared_error(y_true_usd, y_pred_usd))
    mape = np.mean(np.abs((y_true_usd - y_pred_usd) / y_true_usd)) * 100

    results[name] = {
        "R2_log": r2_log, "MAE_log": mae_log, "RMSE_log": rmse_log,
        "R2_usd": r2_usd, "MAE_usd": mae_usd, "RMSE_usd": rmse_usd,
        "MAPE_%": mape,
    }

    print(f"\n=== {name} ===")
    print(f"  R² (log) : {r2_log:.4f}")
    print(f"  R² (USD) : {r2_usd:.4f}")
    print(f"  MAE      : ${mae_usd:,.0f}")
    print(f"  RMSE     : ${rmse_usd:,.0f}")
    print(f"  MAPE     : {mape:.2f}%")

    if r2_log > best_r2:
        best_r2 = r2_log
        best_model = pipe
        best_name = name

print(f"\n🏆 Best model: {best_name}  (R² log = {best_r2:.4f})")

# ---------- 6. Save best model + category maps ----------
joblib.dump(best_model, "model.pkl")

categories = {c: sorted(df[c].astype(str).unique().tolist()) for c in cat_cols}
numeric_ranges = {c: {"min": float(df[c].min()), "max": float(df[c].max()),
                      "median": float(df[c].median())} for c in num_cols}

with open("categories.json", "w") as f:
    json.dump({"categories": categories,
               "numeric_ranges": numeric_ranges}, f, indent=2)

print("Saved model.pkl and categories.json")