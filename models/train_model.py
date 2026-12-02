"""
models/train_model.py

Trains the FinSight AI fraud detection model and saves it for the app.

Run from the project folder:   python -m models.train_model

What it does
1. Loads data/raw/transactions.csv (synthetic UPI research dataset).
2. Splits 80/20, stratified on is_fraud, random_state=42
   (the same split used in the research notebooks).
3. Builds one scikit-learn Pipeline: imputation + one-hot encoding + Random Forest.
4. Compares three ways of handling class imbalance (on the same split):
      - no handling
      - class_weight="balanced"   <- the model the app uses
      - SMOTE (applied to the training data only, inside the pipeline)
5. Evaluates with precision, recall, F1, ROC-AUC and PR-AUC (not accuracy alone).
6. Sets rank-based risk bands from the test-set score distribution.
7. Saves models/fraud_model.pkl, models/model_metadata.json and data/sample_batch.csv.
"""

import json

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from config import settings
from src.ml import CATEGORICAL_FEATURES, NUMERIC_FEATURES, FEATURES, add_derived_columns


def build_pipeline(imbalance: str) -> Pipeline:
    """Create preprocessing + Random Forest for one imbalance strategy."""
    preprocessor = ColumnTransformer(
        transformers=[
            # Fill the intentional missing values with the training median
            ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            # Turn text categories into 0/1 columns; ignore unseen categories
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )
    forest = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        class_weight="balanced" if imbalance == "class_weight" else None,
        random_state=settings.RANDOM_STATE,
        n_jobs=-1,
    )
    if imbalance == "smote":
        # imblearn's Pipeline applies SMOTE during fit only, never to test data
        return ImbPipeline([("prep", preprocessor),
                            ("smote", SMOTE(random_state=settings.RANDOM_STATE)),
                            ("model", forest)])
    return Pipeline([("prep", preprocessor), ("model", forest)])


def evaluate(y_true, scores, threshold=0.5) -> dict:
    """Imbalance-aware metrics at a given decision threshold."""
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 3),
        "recall": round(recall_score(y_true, y_pred), 3),
        "f1": round(f1_score(y_true, y_pred), 3),
        "roc_auc": round(roc_auc_score(y_true, scores), 3),
        "pr_auc": round(average_precision_score(y_true, scores), 3),
        "accuracy": round(accuracy_score(y_true, y_pred), 3),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main():
    print("Loading data ...")
    df = add_derived_columns(pd.read_csv(settings.TRANSACTIONS_CSV))
    X, y = df[FEATURES], df[settings.TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=settings.TEST_SIZE, stratify=y, random_state=settings.RANDOM_STATE
    )
    print(f"Train: {len(X_train)} rows ({y_train.mean():.2%} fraud) | "
          f"Test: {len(X_test)} rows ({y_test.mean():.2%} fraud)")

    comparison, models = {}, {}
    for name in ["none", "class_weight", "smote"]:
        print(f"Training Random Forest with imbalance handling = {name} ...")
        pipe = build_pipeline(name).fit(X_train, y_train)
        scores = pipe.predict_proba(X_test)[:, 1]
        comparison[name] = evaluate(y_test, scores)
        models[name] = (pipe, scores)

    # The app uses the class_weight model
    model, test_scores = models["class_weight"]

    # Rank-based risk bands: top 5% of test scores = High, next 15% = Medium
    high_cut = float(np.quantile(test_scores, 1 - settings.HIGH_RISK_TOP_SHARE))
    medium_cut = float(np.quantile(test_scores, 1 - settings.HIGH_RISK_TOP_SHARE - settings.MEDIUM_RISK_NEXT_SHARE))
    bands = np.where(test_scores >= high_cut, "High", np.where(test_scores >= medium_cut, "Medium", "Low"))
    band_table = {
        b: {"transactions": int((bands == b).sum()),
            "actual_fraud_rate": round(float(y_test[bands == b].mean()), 3)}
        for b in ["High", "Medium", "Low"]
    }

    # Metrics if the app flags everything Medium or High as "potentially fraudulent"
    flagged_metrics = evaluate(y_test, test_scores, threshold=medium_cut)

    metadata = {
        "dataset": "Synthetic UPI transactions (student research dataset, 20,000 rows)",
        "model": "RandomForestClassifier(class_weight='balanced', n_estimators=300, min_samples_leaf=5)",
        "features": FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "test_fraud_rate": round(float(y_test.mean()), 4),
        "imbalance_comparison_threshold_0_5": comparison,
        "risk_thresholds": {"high": round(high_cut, 4), "medium": round(medium_cut, 4)},
        "risk_band_table": band_table,
        "flagged_medium_or_high_metrics": flagged_metrics,
        "category_options": {c: sorted(df[c].dropna().unique().tolist()) for c in CATEGORICAL_FEATURES},
        "numeric_medians": {c: float(X_train[c].median()) for c in NUMERIC_FEATURES},
    }

    settings.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, settings.MODEL_PATH, compress=3)
    settings.MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2))

    # Small sample of TEST rows for the Batch Detection page (never seen in training)
    sample = df.loc[X_test.index].sample(300, random_state=settings.RANDOM_STATE)
    sample.drop(columns=["is_night_transaction"]).to_csv(settings.SAMPLE_BATCH_CSV, index=False)

    print("\nImbalance handling comparison (test set, threshold 0.5):")
    print(pd.DataFrame(comparison).T[["precision", "recall", "f1", "roc_auc", "pr_auc"]])
    print(f"\nRisk thresholds: High >= {high_cut:.3f}, Medium >= {medium_cut:.3f}")
    print("Fraud rate per band:", band_table)
    print(f"\nSaved {settings.MODEL_PATH.name}, {settings.MODEL_METADATA_PATH.name}, {settings.SAMPLE_BATCH_CSV.name}")


if __name__ == "__main__":
    main()
