"""
models/train_isolation_forest.py
---------------------------------
Train an Isolation Forest (unsupervised) on the Kaggle Credit Card Fraud dataset.
Logs metrics and saves the fitted model.

Usage:
    python models/train_isolation_forest.py \
        --data data/raw/creditcard.csv \
        --output models/saved_models/isolation_forest.pkl
"""

import argparse
import logging
import os
import pickle
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# ─── Feature list ─────────────────────────────────────────────────────────────
FEATURE_COLS = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def load_data(path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time-based train/test split (first 80% → train, last 20% → test)."""
    log.info("Loading dataset from %s …", path)
    df = pd.read_csv(path)
    df = df.sort_values("Time").reset_index(drop=True)
    split = int(len(df) * 0.8)
    return df.iloc[:split], df.iloc[split:]


def preprocess(train_df: pd.DataFrame, test_df: pd.DataFrame):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[FEATURE_COLS])
    X_test = scaler.transform(test_df[FEATURE_COLS])
    y_test = test_df["Class"].values
    return X_train, X_test, y_test, scaler


def map_scores_to_labels(scores: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    """
    IsolationForest.score_samples() returns values in (-inf, 0].
    More negative  → more anomalous.
    We flip the sign so higher value = more anomalous (like a fraud probability).
    """
    return (scores < threshold).astype(int)


def evaluate(y_true: np.ndarray, scores: np.ndarray) -> dict:
    # Flip: lower IF score = more anomalous = fraud
    anomaly_scores = -scores  # now: higher = more anomalous

    # Compute PR-AUC over the full score range
    pr_auc = average_precision_score(y_true, anomaly_scores)

    # Threshold at 0 (default IF boundary)
    y_pred = (scores < 0).astype(int)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    log.info("PR-AUC: %.4f | Precision: %.4f | Recall: %.4f | F1: %.4f",
             pr_auc, precision, recall, f1)
    log.info("\n%s", classification_report(y_true, y_pred, target_names=["legit", "fraud"]))
    return {"pr_auc": pr_auc, "precision": precision, "recall": recall, "f1": f1}


def train(contamination: float, n_estimators: int, random_state: int, X_train: np.ndarray):
    log.info("Training Isolation Forest (n_estimators=%d, contamination=%.4f) …",
             n_estimators, contamination)
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        max_samples="auto",
        random_state=random_state,
        n_jobs=-1,
    )
    t0 = time.time()
    model.fit(X_train)
    log.info("Training complete in %.1f s", time.time() - t0)
    return model


def save_artifacts(model, scaler, output_path: str):
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    artifact = {"model": model, "scaler": scaler, "features": FEATURE_COLS}
    with open(out, "wb") as f:
        pickle.dump(artifact, f)
    log.info("Saved model bundle to %s", out)


def main(args):
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    try:
        mlflow.set_tracking_uri(mlflow_uri)
        mlflow.set_experiment("fraud-detection")
    except Exception:
        log.warning("MLflow not reachable — metrics will not be logged remotely.")
        mlflow = None  # type: ignore

    train_df, test_df = load_data(args.data)
    X_train, X_test, y_test, scaler = preprocess(train_df, test_df)

    params = {
        "contamination": args.contamination,
        "n_estimators": args.n_estimators,
        "random_state": args.random_state,
    }

    run_ctx = mlflow.start_run(run_name="isolation-forest") if mlflow else None

    try:
        if mlflow:
            mlflow.log_params(params)

        model = train(**params, X_train=X_train)
        scores = model.score_samples(X_test)
        metrics = evaluate(y_test, scores)

        if mlflow:
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, "isolation_forest_model")

        save_artifacts(model, scaler, args.output)

    finally:
        if run_ctx:
            mlflow.end_run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Isolation Forest for fraud detection")
    parser.add_argument("--data", default="data/raw/creditcard.csv")
    parser.add_argument("--output", default="models/saved_models/isolation_forest.pkl")
    parser.add_argument("--contamination", type=float, default=0.001,
                        help="Expected fraction of anomalies (matches real fraud rate ~0.17%)")
    parser.add_argument("--n-estimators", type=int, default=200, dest="n_estimators")
    parser.add_argument("--random-state", type=int, default=42, dest="random_state")
    args = parser.parse_args()
    main(args)
