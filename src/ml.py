"""
src/ml.py

Everything related to the machine learning model:
- the list of features the model uses
- input validation
- loading the saved model
- prediction + risk band
- SHAP explanation (which features pushed the score up or down)
- batch prediction for uploaded CSV files

No LLM is used in this file. These are the model's own outputs.
"""

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from config import settings

# ---------------------------------------------------------------------------
# Features used by the model (all exist in transactions.csv)
# ---------------------------------------------------------------------------

NUMERIC_FEATURES = [
    "amount",
    "hour_of_day",
    "is_weekend",
    "is_night_transaction",       # derived from hour_of_day (10 PM - 6 AM)
    "time_since_last_txn_min",
    "user_avg_monthly_txn",
    "user_avg_txn_value",
    "user_loyalty_score",
    "new_device_flag",
    "ip_location_mismatch",
    "failed_attempts_last_24h",
    "transaction_velocity",
    "amount_deviation_score",
    "recurring_payment_flag",
]

CATEGORICAL_FEATURES = [
    "transaction_type",
    "payment_app",
    "device_type",
    "user_kyc_status",
    "user_city_tier",
    "receiver_type",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns a user must supply (is_night_transaction is calculated automatically)
REQUIRED_INPUT_COLUMNS = [c for c in FEATURES if c != "is_night_transaction"]

# Columns that may be blank (the dataset has intentional missing values here)
OPTIONAL_NUMERIC = ["time_since_last_txn_min", "transaction_velocity", "amount_deviation_score"]

# Allowed numeric ranges, taken from the data dictionary
NUMERIC_RANGES = {
    "amount": (1, 1_000_000),
    "hour_of_day": (0, 23),
    "is_weekend": (0, 1),
    "time_since_last_txn_min": (-1_000_000, 1_000_000),  # abs() is applied later
    "user_avg_monthly_txn": (0, 1000),
    "user_avg_txn_value": (0, 1_000_000),
    "user_loyalty_score": (0, 1),
    "new_device_flag": (0, 1),
    "ip_location_mismatch": (0, 1),
    "failed_attempts_last_24h": (0, 5),
    "transaction_velocity": (0, 4),
    "amount_deviation_score": (0, 20),
    "recurring_payment_flag": (0, 1),
}

# Friendly names for charts and reports
FEATURE_LABELS = {
    "amount": "Transaction amount",
    "hour_of_day": "Hour of day",
    "is_weekend": "Weekend transaction",
    "is_night_transaction": "Night-time transaction (10 PM-6 AM)",
    "time_since_last_txn_min": "Minutes since last transaction",
    "user_avg_monthly_txn": "User's usual monthly transactions",
    "user_avg_txn_value": "User's usual transaction value",
    "user_loyalty_score": "User loyalty score",
    "new_device_flag": "New / unrecognised device",
    "ip_location_mismatch": "IP location mismatch",
    "failed_attempts_last_24h": "Failed PIN attempts (24h)",
    "transaction_velocity": "Rapid successive transactions",
    "amount_deviation_score": "Amount deviation from user's normal",
    "recurring_payment_flag": "Recurring payment",
    "transaction_type": "Transaction type",
    "payment_app": "Payment app",
    "device_type": "Device type",
    "user_kyc_status": "KYC status",
    "user_city_tier": "City tier",
    "receiver_type": "Receiver type",
}


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare raw columns exactly as in the research preprocessing:
    - is_night_transaction is calculated from hour_of_day (10 PM - 6 AM)
    - time_since_last_txn_min uses its absolute value, because ~44% of rows in the
      synthetic data are negative (a generation artefact, handled the same way
      as time_since_last_txn_abs in the research notebooks)
    """
    df = df.copy()
    if "time_since_last_txn_min" in df.columns:
        df["time_since_last_txn_min"] = pd.to_numeric(df["time_since_last_txn_min"], errors="coerce").abs()
    hour = pd.to_numeric(df["hour_of_day"], errors="coerce")
    df["is_night_transaction"] = ((hour < 6) | (hour >= 22)).astype(int)
    return df


# ---------------------------------------------------------------------------
# Loading the saved model
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_model():
    """Load the trained pipeline once and reuse it."""
    import joblib

    if not settings.MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Run `python -m models.train_model` from the project folder."
        )
    return joblib.load(settings.MODEL_PATH)


@lru_cache(maxsize=1)
def load_metadata() -> dict:
    """Load metrics, thresholds and dropdown options saved during training."""
    if not settings.MODEL_METADATA_PATH.exists():
        raise FileNotFoundError(
            "model_metadata.json not found. Run `python -m models.train_model`."
        )
    return json.loads(settings.MODEL_METADATA_PATH.read_text())


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_transaction(txn: dict) -> list:
    """Return a list of error messages. An empty list means the input is valid."""
    errors = []
    meta = load_metadata()

    for col in REQUIRED_INPUT_COLUMNS:
        value = txn.get(col)
        missing = value is None or (isinstance(value, float) and np.isnan(value)) or value == ""
        if missing:
            if col not in OPTIONAL_NUMERIC:
                errors.append(f"'{col}' is missing.")
            continue

        if col in NUMERIC_RANGES:
            try:
                number = float(value)
            except (TypeError, ValueError):
                errors.append(f"'{col}' must be a number.")
                continue
            low, high = NUMERIC_RANGES[col]
            if not low <= number <= high:
                errors.append(f"'{col}' must be between {low} and {high} (got {value}).")

        if col in CATEGORICAL_FEATURES and value not in meta["category_options"][col]:
            errors.append(f"'{col}' has an unknown value '{value}'.")

    return errors


def validate_batch_columns(df: pd.DataFrame) -> list:
    """Return the required columns that are missing from an uploaded CSV."""
    return [c for c in REQUIRED_INPUT_COLUMNS if c not in df.columns]


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def risk_band(score: float) -> str:
    """Map a model score to a rank-based review-priority band."""
    thresholds = load_metadata()["risk_thresholds"]
    if score >= thresholds["high"]:
        return "High"
    if score >= thresholds["medium"]:
        return "Medium"
    return "Low"


def _to_frame(txn: dict) -> pd.DataFrame:
    """Turn one transaction dict into a one-row DataFrame in model column order."""
    row = {c: txn.get(c) for c in REQUIRED_INPUT_COLUMNS}
    df = add_derived_columns(pd.DataFrame([row]))
    for c in NUMERIC_FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[FEATURES]


def predict_transaction(txn: dict) -> dict:
    """Predict one transaction. Returns score, risk band and label."""
    model = load_model()
    score = float(model.predict_proba(_to_frame(txn))[0, 1])
    band = risk_band(score)
    return {
        "score": round(score, 4),
        "risk_band": band,
        # Medium or High = flagged for review, as documented in the README
        "prediction": "Potentially fraudulent" if band in ("High", "Medium") else "Likely legitimate",
    }


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Score every row of an uploaded CSV and add prediction columns."""
    model = load_model()
    data = add_derived_columns(df)
    for c in NUMERIC_FEATURES:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    scores = model.predict_proba(data[FEATURES])[:, 1]

    result = df.copy()
    result["fraud_score"] = scores.round(4)
    result["risk_band"] = [risk_band(s) for s in scores]
    result["prediction"] = np.where(result["risk_band"] == "Low", "Likely legitimate", "Potentially fraudulent")
    return result


# ---------------------------------------------------------------------------
# SHAP explanation
# ---------------------------------------------------------------------------

def explain_transaction(txn: dict, top_n: int = 6) -> list:
    """
    Use SHAP TreeExplainer to find which features pushed this transaction's
    fraud score up (positive) or down (negative).

    One-hot columns (e.g. payment_app_GPay) are added back together so each
    original feature gets one SHAP value. Returns [] if SHAP fails.
    """
    try:
        import shap

        model = load_model()
        prep, forest = model.named_steps["prep"], model.named_steps["model"]
        X = _to_frame(txn)
        X_transformed = prep.transform(X)

        explainer = shap.TreeExplainer(forest)
        values = explainer.shap_values(X_transformed)
        # Newer SHAP returns (rows, features, classes); older returns a list per class
        values = values[1] if isinstance(values, list) else values[..., 1]
        values = np.asarray(values)[0]

        # Map every transformed column back to its original feature name
        per_feature = {}
        for name, value in zip(prep.get_feature_names_out(), values):
            kind, column = name.split("__", 1)
            original = column if kind == "num" else next(c for c in CATEGORICAL_FEATURES if column.startswith(c + "_"))
            per_feature[original] = per_feature.get(original, 0.0) + float(value)

        ranked = sorted(per_feature.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_n]
        return [
            {
                "feature": f,
                "label": FEATURE_LABELS.get(f, f),
                "value": X.iloc[0][f],
                "shap_value": round(v, 4),
                "direction": "increases risk" if v > 0 else "decreases risk",
            }
            for f, v in ranked
        ]
    except Exception as exc:  # graceful fallback – the app keeps working
        print(f"SHAP explanation failed: {exc}")
        return []


def shap_summary_text(shap_items: list) -> str:
    """Plain-English sentences built directly from SHAP values (no LLM)."""
    if not shap_items:
        return "SHAP explanation is not available for this prediction."
    lines = []
    for item in shap_items:
        value = item["value"]
        if isinstance(value, float) and np.isnan(value):
            value = "missing"
        lines.append(f"- {item['label']} = {value}: {item['direction']} (SHAP {item['shap_value']:+.3f})")
    return "\n".join(lines)
