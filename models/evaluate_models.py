"""
models/evaluate_models.py
--------------------------
Load both saved models and print a side-by-side comparison table.

Usage:
    python models/evaluate_models.py --data data/raw/creditcard.csv
"""

import argparse
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

TARGET_COL = "Class"


def load_bundle(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def get_test_data(data_path: str, feature_cols: list, scaler) -> tuple:
    df = pd.read_csv(data_path).sort_values("Time").reset_index(drop=True)
    split = int(len(df) * 0.8)
    test_df = df.iloc[split:]
    X_test = scaler.transform(test_df[feature_cols])
    y_test = test_df[TARGET_COL].values
    return X_test, y_test


def evaluate_xgboost(bundle: dict, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    model = bundle["model"]
    threshold = bundle.get("threshold", 0.5)
    proba = model.predict_proba(X_test)[:, 1]
    y_pred = (proba >= threshold).astype(int)
    return {
        "model": "XGBoost",
        "pr_auc": average_precision_score(y_test, proba),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }


def evaluate_isolation_forest(bundle: dict, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    model = bundle["model"]
    scores = model.score_samples(X_test)
    anomaly_scores = -scores
    y_pred = (scores < 0).astype(int)
    return {
        "model": "Isolation Forest",
        "pr_auc": average_precision_score(y_test, anomaly_scores),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }


def main(args):
    xgb_path = Path(args.xgb_model)
    if_path = Path(args.if_model)

    results = []

    if xgb_path.exists():
        xgb_bundle = load_bundle(str(xgb_path))
        X_test, y_test = get_test_data(args.data, xgb_bundle["features"], xgb_bundle["scaler"])
        results.append(evaluate_xgboost(xgb_bundle, X_test, y_test))
    else:
        log.warning("XGBoost model not found at %s — train it first.", xgb_path)

    if if_path.exists():
        if_bundle = load_bundle(str(if_path))
        X_test_if, y_test_if = get_test_data(args.data, if_bundle["features"], if_bundle["scaler"])
        results.append(evaluate_isolation_forest(if_bundle, X_test_if, y_test_if))
    else:
        log.warning("Isolation Forest not found at %s — train it first.", if_path)

    if not results:
        log.error("No models found. Run training scripts first.")
        return

    df = pd.DataFrame(results).set_index("model")
    df = df.applymap(lambda x: f"{x:.4f}")

    print("\n" + "=" * 60)
    print("  Model Comparison — Credit Card Fraud Detection")
    print("  (Test set: last 20% of data, time-ordered split)")
    print("=" * 60)
    print(df.to_string())
    print("=" * 60)
    print("\nNote: PR-AUC is the primary metric for imbalanced datasets.")
    print("      ROC-AUC is NOT used — it's misleading at 0.17% fraud rate.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare both trained models")
    parser.add_argument("--data", default="data/raw/creditcard.csv")
    parser.add_argument("--xgb-model", default="models/saved_models/xgboost_model.pkl",
                        dest="xgb_model")
    parser.add_argument("--if-model", default="models/saved_models/isolation_forest.pkl",
                        dest="if_model")
    args = parser.parse_args()
    main(args)
