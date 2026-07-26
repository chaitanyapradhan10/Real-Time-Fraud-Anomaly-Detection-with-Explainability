"""
models/train_xgboost.py
------------------------
Train an XGBoost classifier on the Kaggle Credit Card Fraud dataset.
Uses time-based train/test split, SMOTE oversampling, and logs to MLflow.

Usage:
    python models/train_xgboost.py \
        --data data/raw/creditcard.csv \
        --output models/saved_models/xgboost_model.pkl
"""

import argparse
import logging
import os
import pickle
import sys
import time
from pathlib import Path

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

FEATURE_COLS = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET_COL = "Class"


def load_data(path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time-based train/test split (80/20)."""
    log.info("Loading dataset from %s …", path)
    df = pd.read_csv(path)
    df = df.sort_values("Time").reset_index(drop=True)
    split = int(len(df) * 0.8)
    train_df = df.iloc[:split]
    test_df = df.iloc[split:]
    log.info("Train: %d rows | Test: %d rows", len(train_df), len(test_df))
    log.info("Train fraud rate: %.4f%% | Test fraud rate: %.4f%%",
             train_df[TARGET_COL].mean() * 100, test_df[TARGET_COL].mean() * 100)
    return train_df, test_df


def preprocess(train_df: pd.DataFrame, test_df: pd.DataFrame, use_smote: bool):
    scaler = StandardScaler()
    X_train_raw = scaler.fit_transform(train_df[FEATURE_COLS])
    X_test = scaler.transform(test_df[FEATURE_COLS])
    y_train_raw = train_df[TARGET_COL].values
    y_test = test_df[TARGET_COL].values

    if use_smote:
        log.info("Applying SMOTE to balance training set …")
        sm = SMOTE(random_state=42)
        X_train, y_train = sm.fit_resample(X_train_raw, y_train_raw)
        log.info("After SMOTE — Train: %d rows (fraud: %d)", len(X_train), y_train.sum())
    else:
        X_train, y_train = X_train_raw, y_train_raw

    return X_train, y_train, X_test, y_test, scaler


def compute_scale_pos_weight(y_train: np.ndarray) -> float:
    """Compute ratio of negatives to positives for XGBoost imbalance handling."""
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    spw = n_neg / n_pos
    log.info("scale_pos_weight = %.2f (neg: %d / pos: %d)", spw, n_neg, n_pos)
    return spw


def train(
    X_train, y_train, scale_pos_weight: float,
    n_estimators: int, max_depth: int, learning_rate: float,
    subsample: float, use_smote: bool
) -> XGBClassifier:
    # When SMOTE is used, classes are balanced so scale_pos_weight ≈ 1
    spw = 1.0 if use_smote else scale_pos_weight
    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        scale_pos_weight=spw,
        eval_metric="aucpr",
        use_label_encoder=False,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    log.info("Training XGBoost (n_estimators=%d, max_depth=%d, lr=%.3f) …",
             n_estimators, max_depth, learning_rate)
    t0 = time.time()
    model.fit(X_train, y_train, verbose=False)
    log.info("Training complete in %.1f s", time.time() - t0)
    return model


def evaluate(model: XGBClassifier, X_test: np.ndarray, y_test: np.ndarray,
             threshold: float = 0.5) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    y_pred = (proba >= threshold).astype(int)

    pr_auc = average_precision_score(y_test, proba)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    log.info("── Evaluation @ threshold=%.2f ───────────────────────────────", threshold)
    log.info("PR-AUC:    %.4f", pr_auc)
    log.info("Precision: %.4f", precision)
    log.info("Recall:    %.4f", recall)
    log.info("F1:        %.4f", f1)
    log.info("\n%s", classification_report(y_test, y_pred, target_names=["legit", "fraud"]))
    return {"pr_auc": pr_auc, "precision": precision, "recall": recall, "f1": f1}


def save_artifacts(model, scaler, output_path: str, threshold: float):
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": model,
        "scaler": scaler,
        "features": FEATURE_COLS,
        "threshold": threshold,
        "model_type": "xgboost",
    }
    with open(out, "wb") as f:
        pickle.dump(artifact, f)
    log.info("Saved model bundle to %s", out)


def main(args):
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    _mlflow_available = True
    try:
        mlflow.set_tracking_uri(mlflow_uri)
        mlflow.set_experiment("fraud-detection")
    except Exception:
        log.warning("MLflow not reachable — metrics will not be logged remotely.")
        _mlflow_available = False

    train_df, test_df = load_data(args.data)
    X_train, y_train, X_test, y_test, scaler = preprocess(train_df, test_df, args.smote)
    spw = compute_scale_pos_weight(y_train)

    params = {
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "learning_rate": args.lr,
        "subsample": args.subsample,
        "use_smote": args.smote,
        "threshold": args.threshold,
    }

    run_id = None
    if _mlflow_available:
        with mlflow.start_run(run_name="xgboost") as run:
            run_id = run.info.run_id
            mlflow.log_params(params)
            model = train(X_train, y_train, spw, **{k: v for k, v in params.items()
                                                    if k not in ("threshold",)})
            metrics = evaluate(model, X_test, y_test, threshold=args.threshold)
            mlflow.log_metrics(metrics)
            mlflow.xgboost.log_model(model, "xgboost_model")
    else:
        model = train(X_train, y_train, spw, **{k: v for k, v in params.items()
                                                if k not in ("threshold",)})
        metrics = evaluate(model, X_test, y_test, threshold=args.threshold)

    save_artifacts(model, scaler, args.output, args.threshold)
    log.info("Run ID: %s", run_id)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train XGBoost for fraud detection")
    parser.add_argument("--data", default="data/raw/creditcard.csv")
    parser.add_argument("--output", default="models/saved_models/xgboost_model.pkl")
    parser.add_argument("--n-estimators", type=int, default=300, dest="n_estimators")
    parser.add_argument("--max-depth", type=int, default=6, dest="max_depth")
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--smote", action="store_true", default=True,
                        help="Use SMOTE to oversample minority class")
    parser.add_argument("--no-smote", action="store_false", dest="smote")
    args = parser.parse_args()
    main(args)
