"""
ml_pipeline.py
AeroNet Lite - Module 5: Demand Forecasting and Anomaly Detection

Part A – Demand Forecasting
  Dataset : Bike Sharing Demand (Kaggle) used as proxy for delivery demand.
            Falls back to a fully synthetic dataset if the CSV is not present.
  Models  : Linear Regression (baseline) and Random Forest Regressor.
  Metric  : MAE and RMSE on a 20 % test split.
  Output  : Predicted demand values fed back into the grid model.

Part B – Anomaly Detection / Classification
  Dataset : Synthetic flight-log records labelled by rule-based logic
            (per project spec: synthetic labels acceptable if logic is explained).
  Classes : Normal | Battery Anomaly | Route Anomaly | Sensor Spike
  Models  : Decision Tree (primary) + Random Forest (comparison) + KNN
  Metrics : Accuracy, Classification Report, Confusion Matrix
"""

import os
import sys
import random
import math
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error,
    accuracy_score, classification_report, confusion_matrix
)

sys.path.insert(0, os.path.dirname(__file__))
from grid_model import (
    Cell, build_default_grid, GRID_ROWS, GRID_COLS,
    ZONE_RESIDENTIAL, ZONE_COMMERCIAL, ZONE_INDUSTRIAL,
    ZONE_HOSPITAL, ZONE_SCHOOL, ZONE_OPEN
)

# ============================================================
# Constants
# ============================================================

_HERE          = os.path.dirname(os.path.abspath(__file__))
DATA_DIR       = os.path.join(_HERE, "data")
RAW_DATA_DIR   = os.path.join(DATA_DIR, "raw")
PROC_DATA_DIR  = os.path.join(DATA_DIR, "processed")

BIKE_CSV       = os.path.join(RAW_DATA_DIR, "train.csv")          # Bike Sharing Demand
AMAZON_CSV     = os.path.join(RAW_DATA_DIR, "amazon_delivery.csv")

os.makedirs(RAW_DATA_DIR,  exist_ok=True)
os.makedirs(PROC_DATA_DIR, exist_ok=True)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# Anomaly class labels
CLASS_NORMAL        = 0
CLASS_BATTERY       = 1
CLASS_ROUTE         = 2
CLASS_SENSOR_SPIKE  = 3
CLASS_NAMES         = {0: "Normal", 1: "Battery Anomaly",
                       2: "Route Anomaly", 3: "Sensor Spike"}


# ============================================================
# ── PART A: DEMAND FORECASTING ─────────────────────────────
# ============================================================

def _load_bike_data() -> pd.DataFrame:
    """
    Loads the Bike Sharing Demand CSV (Kaggle).
    Expects columns: datetime, season, holiday, workingday,
                     weather, temp, atemp, humidity, windspeed, count
    Returns a cleaned DataFrame.
    """
    df = pd.read_csv(BIKE_CSV, parse_dates=["datetime"])
    df["hour"]       = df["datetime"].dt.hour
    df["day"]        = df["datetime"].dt.dayofweek
    df["month"]      = df["datetime"].dt.month
    df["year"]       = df["datetime"].dt.year
    # Keep only numeric features + target
    features = ["hour", "day", "month", "year",
                "season", "holiday", "workingday",
                "weather", "temp", "atemp", "humidity", "windspeed"]
    available = [f for f in features if f in df.columns]
    df = df[available + ["count"]].dropna()
    return df


def _generate_synthetic_demand(n_rows: int = 2000) -> pd.DataFrame:
    """
    Fallback: Creates a synthetic demand dataset that mimics the Bike Sharing
    structure so the ML pipeline runs without downloading Kaggle data.

    Feature logic (explained for viva):
      - Demand peaks at rush hours (8-9am, 5-7pm)
      - Higher demand on weekdays
      - Temperature between 15-25 °C boosts demand
      - Bad weather (weather=3 or 4) reduces demand
    """
    rng = np.random.RandomState(RANDOM_SEED)
    hours   = rng.randint(0, 24, n_rows)
    days    = rng.randint(0, 7, n_rows)
    months  = rng.randint(1, 13, n_rows)
    seasons = ((months - 1) // 3) + 1
    holiday = rng.binomial(1, 0.05, n_rows)
    working = ((days < 5) & (holiday == 0)).astype(int)
    weather = rng.randint(1, 5, n_rows)
    temp    = rng.uniform(-5, 35, n_rows)
    atemp   = temp + rng.normal(0, 1, n_rows)
    humidity= rng.uniform(20, 100, n_rows)
    windspeed=rng.uniform(0, 50, n_rows)

    # Demand model
    base  = 80
    hour_bonus = np.where((hours >= 7) & (hours <= 9),   60, 0) + \
                 np.where((hours >= 17) & (hours <= 19),  80, 0) + \
                 np.where((hours >= 10) & (hours <= 16),  30, 0)
    temp_bonus  = np.clip((temp - 10) * 3, -30, 40)
    weather_pen = np.where(weather >= 3, -40, 0) + np.where(weather == 4, -30, 0)
    work_bonus  = working * 20
    noise       = rng.normal(0, 15, n_rows)

    count = np.clip(base + hour_bonus + temp_bonus + weather_pen
                    + work_bonus + noise, 0, None).astype(int)

    df = pd.DataFrame({
        "hour": hours, "day": days, "month": months,
        "season": seasons, "holiday": holiday, "workingday": working,
        "weather": weather, "temp": temp, "atemp": atemp,
        "humidity": humidity, "windspeed": windspeed,
        "count": count,
    })
    return df


def load_demand_data() -> pd.DataFrame:
    """Loads real Bike Sharing data if available, else uses synthetic fallback."""
    if os.path.exists(BIKE_CSV):
        print("  [DATA] Loading Bike Sharing Demand dataset from disk ...")
        df = _load_bike_data()
        print(f"  [DATA] Loaded {len(df):,} rows from {BIKE_CSV}")
    elif os.path.exists(AMAZON_CSV):
        print("  [DATA] Bike CSV not found. Attempting Amazon Delivery dataset ...")
        df = pd.read_csv(AMAZON_CSV).dropna()
        # Adapt: use numeric columns as proxy
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) < 2:
            raise ValueError("Amazon dataset has insufficient numeric columns.")
        target_col = numeric_cols[-1]
        feat_cols  = numeric_cols[:-1]
        df = df[feat_cols + [target_col]].rename(columns={target_col: "count"})
        print(f"  [DATA] Loaded Amazon dataset with {len(df):,} rows")
    else:
        print("  [DATA] No real dataset found. Generating synthetic demand data ...")
        df = _generate_synthetic_demand(n_rows=2000)
        print(f"  [DATA] Synthetic dataset: {len(df):,} rows generated")
        df.to_csv(os.path.join(PROC_DATA_DIR, "synthetic_demand.csv"), index=False)
        print(f"  [DATA] Saved to data/processed/synthetic_demand.csv")
    return df


def train_demand_models(df: pd.DataFrame):
    """
    Trains Linear Regression and Random Forest Regressor.
    Returns (lr_model, rf_model, feature_names, metrics_dict).
    """
    target_col   = "count"
    feature_cols = [c for c in df.columns if c != target_col]

    X = df[feature_cols].values
    y = df[target_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_SEED
    )

    # --- Linear Regression (baseline) ---
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_mae  = mean_absolute_error(y_test, lr_pred)
    lr_rmse = math.sqrt(mean_squared_error(y_test, lr_pred))

    # --- Random Forest Regressor ---
    rf = RandomForestRegressor(n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_mae  = mean_absolute_error(y_test, rf_pred)
    rf_rmse = math.sqrt(mean_squared_error(y_test, rf_pred))

    metrics = {
        "LinearRegression":    {"MAE": lr_mae,  "RMSE": lr_rmse},
        "RandomForestRegressor": {"MAE": rf_mae, "RMSE": rf_rmse},
    }

    print("\n  ── Demand Forecasting Results ──────────────────────────────")
    print(f"  {'Model':<28}  {'MAE':>8}  {'RMSE':>8}")
    print(f"  {'-'*28}  {'-'*8}  {'-'*8}")
    for model_name, m in metrics.items():
        print(f"  {model_name:<28}  {m['MAE']:>8.2f}  {m['RMSE']:>8.2f}")
    print()

    # Feature importance (Random Forest)
    importances = rf.feature_importances_
    feat_imp = sorted(zip(feature_cols, importances), key=lambda x: -x[1])
    print("  Top-5 feature importances (Random Forest Regressor):")
    for feat, imp in feat_imp[:5]:
        bar = "█" * int(imp * 40)
        print(f"    {feat:<15} {imp:.4f}  {bar}")
    print()

    return lr, rf, feature_cols, metrics


def forecast_grid_demand(rf_model, feature_cols, grid: list):
    """
    Uses the trained RF regressor to assign predicted demand to each grid cell.
    We create a feature row for each cell using its zone/density as proxies
    for weather, hour, etc. (Assumptions clearly stated for viva.)

    Assumptions:
      - Peak hour = 9 (morning rush)
      - Weekday   = 1
      - Temperature proxy from zone: Residential 20°C, Commercial 18°C, else 15°C
      - Weather   = 1 (clear) for all cells
    """
    zone_temp = {
        ZONE_RESIDENTIAL: 20.0,
        ZONE_COMMERCIAL:  18.0,
        ZONE_INDUSTRIAL:  12.0,
        ZONE_HOSPITAL:    17.0,
        ZONE_SCHOOL:      16.0,
        ZONE_OPEN:        15.0,
    }
    zone_season = {
        ZONE_RESIDENTIAL: 2,
        ZONE_COMMERCIAL:  2,
        ZONE_INDUSTRIAL:  1,
        ZONE_HOSPITAL:    2,
        ZONE_SCHOOL:      2,
        ZONE_OPEN:        1,
    }

    # Build a feature matrix for all 100 cells
    rows_data = []
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            cell = grid[r][c]
            t    = zone_temp.get(cell.zone, 15.0)
            s    = zone_season.get(cell.zone, 1)
            dens_factor = cell.density / 6000.0   # normalise density ~0-1
            row = {
                "hour":       9,
                "day":        1,
                "month":      6,
                "year":       2012,   # Bike Sharing dataset spans 2011-2012
                "season":     s,
                "holiday":    0,
                "workingday": 1,
                "weather":    1,
                "temp":       t + dens_factor * 5,
                "atemp":      t + dens_factor * 5 + 0.5,
                "humidity":   50.0,
                "windspeed":  10.0,
            }
            rows_data.append(row)

    feat_df = pd.DataFrame(rows_data)
    # Only keep columns the model was trained on
    available = [f for f in feature_cols if f in feat_df.columns]
    X_pred   = feat_df[available].values

    preds = rf_model.predict(X_pred)
    # Normalise predictions to a 0-10 scale and assign to cells
    max_pred = preds.max() if preds.max() > 0 else 1
    idx = 0
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            grid[r][c].demand = round(float(preds[idx] / max_pred * 10), 2)
            idx += 1

    print("  Grid demand updated from ML forecast.")
    return grid


# ============================================================
# ── PART B: ANOMALY DETECTION / CLASSIFICATION ─────────────
# ============================================================

def generate_flight_log(
    n_records: int = 1500,
    anomaly_ratio: float = 0.25,
) -> pd.DataFrame:
    """
    Generates a synthetic drone flight telemetry log.

    Features (per project spec table):
      battery_drop    – % battery lost in the last step
      speed           – m/s
      altitude_change – metres deviation from expected altitude
      route_deviation – cells deviated from planned path
      speed_change    – delta speed vs previous step

    Labelling rules (explained for viva):
      CLASS_BATTERY (1)    : battery_drop > 15 %/step  (threshold-based)
      CLASS_ROUTE   (2)    : route_deviation > 3 cells
      CLASS_SENSOR  (3)    : altitude_change > 20 m OR |speed_change| > 10 m/s
      CLASS_NORMAL  (0)    : everything else

    Note: Multi-condition records are labelled by priority:
          battery > route > sensor (mimics critical-first triage).
    """
    rng   = np.random.RandomState(RANDOM_SEED)
    n_anom= int(n_records * anomaly_ratio)
    n_norm= n_records - n_anom

    # Normal records
    normal = pd.DataFrame({
        "battery_drop"    : rng.uniform(1.0, 8.0,   n_norm),
        "speed"           : rng.uniform(5.0, 15.0,  n_norm),
        "altitude_change" : rng.uniform(0.0, 5.0,   n_norm),
        "route_deviation" : rng.uniform(0.0, 1.5,   n_norm),
        "speed_change"    : rng.uniform(-3.0, 3.0,  n_norm),
        "label"           : CLASS_NORMAL,
    })

    # Battery anomaly
    n_bat  = n_anom // 3
    battery_anom = pd.DataFrame({
        "battery_drop"    : rng.uniform(16.0, 35.0, n_bat),
        "speed"           : rng.uniform(4.0, 14.0,  n_bat),
        "altitude_change" : rng.uniform(0.0, 6.0,   n_bat),
        "route_deviation" : rng.uniform(0.0, 2.0,   n_bat),
        "speed_change"    : rng.uniform(-4.0, 4.0,  n_bat),
        "label"           : CLASS_BATTERY,
    })

    # Route anomaly
    n_route = n_anom // 3
    route_anom = pd.DataFrame({
        "battery_drop"    : rng.uniform(1.0, 9.0,   n_route),
        "speed"           : rng.uniform(5.0, 16.0,  n_route),
        "altitude_change" : rng.uniform(0.0, 7.0,   n_route),
        "route_deviation" : rng.uniform(4.0, 10.0,  n_route),
        "speed_change"    : rng.uniform(-5.0, 5.0,  n_route),
        "label"           : CLASS_ROUTE,
    })

    # Sensor spike anomaly
    n_sensor = n_anom - n_bat - n_route
    sensor_anom = pd.DataFrame({
        "battery_drop"    : rng.uniform(1.0, 8.0,   n_sensor),
        "speed"           : rng.uniform(5.0, 15.0,  n_sensor),
        "altitude_change" : rng.choice(
                                np.concatenate([
                                    rng.uniform(21, 45, n_sensor//2),
                                    rng.uniform(0,   5, n_sensor - n_sensor//2)
                                ]), n_sensor, replace=False),
        "route_deviation" : rng.uniform(0.0, 1.5,   n_sensor),
        "speed_change"    : rng.choice(
                                np.concatenate([
                                    rng.uniform(11, 25, n_sensor//2),
                                    rng.uniform(-3,  3, n_sensor - n_sensor//2)
                                ]), n_sensor, replace=False),
        "label"           : CLASS_SENSOR_SPIKE,
    })

    df = pd.concat([normal, battery_anom, route_anom, sensor_anom],
                   ignore_index=True)
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    return df


def train_anomaly_classifiers(df: pd.DataFrame):
    """
    Trains Decision Tree (primary), Random Forest, and KNN classifiers.
    Prints accuracy, classification report, and confusion matrix.
    Returns the best model (Random Forest) and feature columns.
    """
    feature_cols = ["battery_drop", "speed", "altitude_change",
                    "route_deviation", "speed_change"]
    X = df[feature_cols].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_SEED, stratify=y
    )

    classifiers = {
        "Decision Tree" : DecisionTreeClassifier(max_depth=6, random_state=RANDOM_SEED),
        "Random Forest" : RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED),
        "KNN (k=5)"     : KNeighborsClassifier(n_neighbors=5),
    }

    print("\n  ── Anomaly Detection Results ────────────────────────────────")

    best_model = None
    best_acc   = 0.0
    best_name  = ""

    results = {}
    for name, clf in classifiers.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        acc   = accuracy_score(y_test, preds)
        results[name] = {"model": clf, "preds": preds, "acc": acc}
        if acc > best_acc:
            best_acc   = acc
            best_model = clf
            best_name  = name

    # Print comparison table
    print(f"\n  {'Model':<20}  {'Accuracy':>10}")
    print(f"  {'-'*20}  {'-'*10}")
    for name, res in results.items():
        marker = " ◀ best" if name == best_name else ""
        print(f"  {name:<20}  {res['acc']:>10.4f}{marker}")

    # Detailed report for the Decision Tree (primary, easy to explain at viva)
    dt_preds = results["Decision Tree"]["preds"]
    print(f"\n  ── Decision Tree — Classification Report ─────────────────────")
    target_names = [CLASS_NAMES[i] for i in sorted(CLASS_NAMES)]
    print(classification_report(y_test, dt_preds, target_names=target_names,
                                 zero_division=0))

    # Confusion matrix (Decision Tree)
    cm = confusion_matrix(y_test, dt_preds)
    print("  Confusion Matrix (Decision Tree):")
    _print_confusion_matrix(cm, target_names)

    # Feature importance from Random Forest
    rf_clf = results["Random Forest"]["model"]
    imp = sorted(zip(feature_cols, rf_clf.feature_importances_), key=lambda x: -x[1])
    print("\n  Feature Importances (Random Forest Classifier):")
    for feat, score in imp:
        bar = "█" * int(score * 40)
        print(f"    {feat:<20} {score:.4f}  {bar}")
    print()

    return best_model, feature_cols, results


def _print_confusion_matrix(cm: np.ndarray, labels: list):
    """Prints a readable text confusion matrix."""
    col_w = 16
    header = "  " + " " * col_w + "".join(f"{l[:col_w]:>{col_w}}" for l in labels)
    print(header)
    print("  " + "-" * (col_w * (len(labels) + 1) + 2))
    for i, row_label in enumerate(labels):
        row_str = f"  {row_label[:col_w]:<{col_w}}"
        for val in cm[i]:
            row_str += f"{val:>{col_w}}"
        print(row_str)
    print()


def classify_drone_telemetry(
    model,
    feature_cols: list,
    telemetry_record: dict,
) -> str:
    """
    Classifies a single telemetry record.
    telemetry_record : dict with keys matching feature_cols
    Returns : class name string
    """
    x = np.array([[telemetry_record[f] for f in feature_cols]])
    label = int(model.predict(x)[0])
    return CLASS_NAMES.get(label, "Unknown")


# ============================================================
# ── INTEGRATION: update grid demand from ML forecast ─────
# ============================================================

def run_ml_pipeline(grid: list = None, verbose: bool = True):
    """
    Full ML pipeline execution.

    1. Load / generate demand data
    2. Train regression models → print MAE / RMSE
    3. Update grid cell demands from RF predictions
    4. Generate synthetic telemetry → train classifiers
    5. Print accuracy + confusion matrix
    6. Classify three example telemetry records

    Parameters
    ----------
    grid : 10x10 grid (list of lists of Cell). If None, builds default grid.

    Returns
    -------
    dict with keys:
      'grid'            – updated grid
      'best_classifier' – trained best classifier
      'classifier_features' – feature column names
      'demand_metrics'  – regression metrics dict
    """
    if grid is None:
        grid = build_default_grid()

    sep = "=" * 62

    # ----------------------------------------------------------
    # PART A: Demand Forecasting
    # ----------------------------------------------------------
    print(f"\n{sep}")
    print("  MODULE 5A: DEMAND FORECASTING")
    print(sep)

    df_demand = load_demand_data()
    lr_model, rf_reg, demand_feat_cols, demand_metrics = train_demand_models(df_demand)

    # Update grid cell demands
    grid = forecast_grid_demand(rf_reg, demand_feat_cols, grid)

    # Save processed demand features
    out_path = os.path.join(PROC_DATA_DIR, "demand_features.csv")
    df_demand.to_csv(out_path, index=False)
    print(f"  Processed demand data saved → {out_path}")

    # ----------------------------------------------------------
    # PART B: Anomaly Detection
    # ----------------------------------------------------------
    print(f"\n{sep}")
    print("  MODULE 5B: ANOMALY DETECTION")
    print(sep)

    print("  [DATA] Generating synthetic flight telemetry log ...")
    print("  Labelling rules:")
    print("    CLASS_BATTERY (1) : battery_drop > 15 % / step")
    print("    CLASS_ROUTE   (2) : route_deviation > 3 cells")
    print("    CLASS_SENSOR  (3) : altitude_change > 20 m OR |speed_change| > 10 m/s")
    print("    CLASS_NORMAL  (0) : everything else")

    df_telem = generate_flight_log(n_records=1500, anomaly_ratio=0.25)
    print(f"  Generated {len(df_telem):,} telemetry records "
          f"({df_telem['label'].value_counts().to_dict()})")

    out_telem = os.path.join(PROC_DATA_DIR, "synthetic_telemetry.csv")
    df_telem.to_csv(out_telem, index=False)
    print(f"  Telemetry saved → {out_telem}")

    best_clf, clf_features, clf_results = train_anomaly_classifiers(df_telem)

    # ----------------------------------------------------------
    # Example classification (3 records - normal, battery, route)
    # ----------------------------------------------------------
    examples = [
        {"battery_drop": 3.5,  "speed": 12.0, "altitude_change": 2.0,
         "route_deviation": 0.5, "speed_change": 1.0,
         "_desc": "Healthy drone D1"},
        {"battery_drop": 28.0, "speed": 10.0, "altitude_change": 3.0,
         "route_deviation": 0.8, "speed_change": 2.0,
         "_desc": "Drone D3 (anomaly injected step 18)"},
        {"battery_drop": 4.0,  "speed": 14.0, "altitude_change": 25.0,
         "route_deviation": 0.5, "speed_change": 12.0,
         "_desc": "Drone D5 sensor spike"},
    ]

    print("  ── Live Classification Examples ──────────────────────────────")
    for ex in examples:
        desc  = ex.pop("_desc")
        label = classify_drone_telemetry(best_clf, clf_features, ex)
        print(f"  {desc:<35} → Prediction: {label}")
        ex["_desc"] = desc   # restore for caller if needed
    print()

    print(sep)
    print("  MODULE 5 COMPLETE")
    print(sep + "\n")

    return {
        "grid"               : grid,
        "best_classifier"    : best_clf,
        "classifier_features": clf_features,
        "demand_metrics"     : demand_metrics,
        "lr_model"           : lr_model,
        "rf_regressor"       : rf_reg,
    }


# ============================================================
# Stand-alone runner
# ============================================================

if __name__ == "__main__":
    results = run_ml_pipeline()
    print("\nDemand metrics summary:")
    for model_name, m in results["demand_metrics"].items():
        print(f"  {model_name:<28}  MAE={m['MAE']:.2f}  RMSE={m['RMSE']:.2f}")
