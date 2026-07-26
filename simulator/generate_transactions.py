"""
simulator/generate_transactions.py
------------------------------------
Continuously generates synthetic credit card transactions calibrated to the
Kaggle Credit Card Fraud dataset and publishes them to a Redis Stream.

Key features:
- Bootstrap resampling + Gaussian noise on V-features to create synthetic data
- Realistic class imbalance (~0.17% fraud)
- Gradual concept drift: every DRIFT_EVERY_N transactions, the fraud pattern
  shifts subtly (rotation applied to the top fraud-correlated V-features),
  allowing the monitoring system to detect model degradation.

Usage:
    # Normal streaming mode:
    python simulator/generate_transactions.py

    # Dry-run (no Redis, just print):
    python simulator/generate_transactions.py --dry-run --n 20
"""

import argparse
import json
import logging
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import redis

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger(__name__)

# ─── Configuration from environment ──────────────────────────────────────────
DATA_PATH = os.getenv("DATA_PATH", "data/raw/creditcard.csv")
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_STREAM = os.getenv("REDIS_STREAM", "fraud:transactions")
TX_RATE = float(os.getenv("TX_RATE", 1.0))           # transactions per second
DRIFT_EVERY_N = int(os.getenv("DRIFT_EVERY_N", 500))  # lower for faster demo
DRIFT_MAGNITUDE = float(os.getenv("DRIFT_MAGNITUDE", 0.3))  # rotation angle (radians)

FEATURE_COLS = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET_COL = "Class"


class TransactionSimulator:
    """
    Generates synthetic transactions from a fitted per-class Gaussian model.
    Introduces gradual concept drift every DRIFT_EVERY_N transactions.
    """

    def __init__(self, data_path: str, drift_every_n: int, drift_magnitude: float):
        self.drift_every_n = drift_every_n
        self.drift_magnitude = drift_magnitude
        self.tx_count = 0
        self.drift_count = 0

        log.info("Loading dataset from %s …", data_path)
        df = pd.read_csv(data_path)

        # Separate classes
        legit_df = df[df[TARGET_COL] == 0][FEATURE_COLS]
        fraud_df = df[df[TARGET_COL] == 1][FEATURE_COLS]

        self.fraud_rate = len(fraud_df) / len(df)  # ~0.00172
        log.info("Fraud rate in source data: %.5f%%", self.fraud_rate * 100)

        # Fit per-class Gaussian (mean + covariance) for sampling
        self.legit_mean = legit_df.mean().values
        self.legit_cov = np.cov(legit_df.values, rowvar=False)

        self.fraud_mean = fraud_df.mean().values
        self.fraud_cov = np.cov(fraud_df.values, rowvar=False)

        # Keep raw arrays for bootstrap resampling fallback
        self.legit_data = legit_df.values
        self.fraud_data = fraud_df.values

        # Identify top fraud-correlated V-features for drift targeting
        # Use first two PCA-like features with high absolute fraud mean
        v_cols = [f"V{i}" for i in range(1, 29)]
        v_means_fraud = fraud_df[v_cols].mean().abs().sort_values(ascending=False)
        self.drift_features_idx = [FEATURE_COLS.index(c) for c in v_means_fraud.index[:4]]
        log.info("Top drift-target features: %s", [FEATURE_COLS[i] for i in self.drift_features_idx])

        # Noise scale for synthetic perturbation
        self.noise_scale = 0.05

    def _rotation_matrix_2d(self, angle: float) -> np.ndarray:
        """2x2 rotation matrix."""
        return np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle),  np.cos(angle)]])

    def _apply_drift(self):
        """
        Shift the fraud distribution by rotating two of the top V-features.
        This changes the shape of the decision boundary the model was trained on,
        simulating real-world concept drift.
        """
        self.drift_count += 1
        angle = self.drift_magnitude
        rot = self._rotation_matrix_2d(angle)
        i, j = self.drift_features_idx[0], self.drift_features_idx[1]

        # Rotate the fraud mean
        fv = np.array([self.fraud_mean[i], self.fraud_mean[j]])
        rotated = rot @ fv
        self.fraud_mean[i], self.fraud_mean[j] = rotated

        # Rotate fraud data so resampling stays consistent
        self.fraud_data[:, [i, j]] = (rot @ self.fraud_data[:, [i, j]].T).T

        log.warning(
            "⚠️  CONCEPT DRIFT #%d APPLIED — fraud pattern shifted by %.2f rad on features %s & %s",
            self.drift_count, angle,
            FEATURE_COLS[i], FEATURE_COLS[j],
        )

    def _sample_one(self, is_fraud: bool) -> np.ndarray:
        """
        Bootstrap resample a real transaction and add small Gaussian noise.
        Falls back to Gaussian sampling if bootstrap pool is exhausted.
        """
        if is_fraud:
            base = self.fraud_data[np.random.randint(len(self.fraud_data))]
            noise = np.random.normal(0, self.noise_scale, size=len(FEATURE_COLS))
            sample = base + noise
        else:
            base = self.legit_data[np.random.randint(len(self.legit_data))]
            noise = np.random.normal(0, self.noise_scale, size=len(FEATURE_COLS))
            sample = base + noise

        # Clip Amount to non-negative
        amount_idx = FEATURE_COLS.index("Amount")
        sample[amount_idx] = max(0.0, sample[amount_idx])
        return sample

    def next_transaction(self) -> dict:
        """Generate the next synthetic transaction as a dict."""
        self.tx_count += 1

        # Check if it's time to inject drift
        if self.tx_count % self.drift_every_n == 0:
            self._apply_drift()

        # Decide class
        is_fraud = np.random.random() < self.fraud_rate
        features = self._sample_one(is_fraud)

        record = {
            "tx_id": str(uuid.uuid4()),
            "timestamp": time.time(),
            "tx_count": self.tx_count,
            "is_fraud_actual": int(is_fraud),  # ground truth (will be "delayed" in scoring svc)
        }
        for i, col in enumerate(FEATURE_COLS):
            record[col] = round(float(features[i]), 6)

        return record


def run_streaming(simulator: TransactionSimulator, r: redis.Redis, tx_rate: float):
    """Continuously push transactions to Redis Stream."""
    sleep_time = 1.0 / tx_rate
    max_stream_len = 100_000  # trim stream to avoid unbounded memory

    log.info("Starting stream → %s at %.2f tx/sec …", REDIS_STREAM, tx_rate)
    while True:
        t0 = time.monotonic()
        tx = simulator.next_transaction()
        # Redis Streams expect all values to be strings
        payload = {k: str(v) for k, v in tx.items()}
        r.xadd(REDIS_STREAM, payload, maxlen=max_stream_len, approximate=True)

        if tx["tx_count"] % 100 == 0:
            log.info("Published tx #%d | fraud=%s | drift_count=%d",
                     tx["tx_count"], tx["is_fraud_actual"], simulator.drift_count)

        elapsed = time.monotonic() - t0
        to_wait = max(0.0, sleep_time - elapsed)
        time.sleep(to_wait)


def run_dry(simulator: TransactionSimulator, n: int):
    """Print n transactions to stdout without connecting to Redis."""
    fraud_count = 0
    for _ in range(n):
        tx = simulator.next_transaction()
        if tx["is_fraud_actual"]:
            fraud_count += 1
        print(json.dumps(tx, indent=2))
    print(f"\n--- Dry run complete: {n} transactions, {fraud_count} fraud ---")


def main():
    parser = argparse.ArgumentParser(description="Fraud transaction simulator")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print transactions to stdout instead of Redis")
    parser.add_argument("--n", type=int, default=20,
                        help="Number of transactions in dry-run mode")
    parser.add_argument("--data", default=DATA_PATH,
                        help="Path to creditcard.csv")
    parser.add_argument("--rate", type=float, default=TX_RATE,
                        help="Transactions per second")
    parser.add_argument("--drift-every", type=int, default=DRIFT_EVERY_N, dest="drift_every")
    args = parser.parse_args()

    simulator = TransactionSimulator(
        data_path=args.data,
        drift_every_n=args.drift_every,
        drift_magnitude=DRIFT_MAGNITUDE,
    )

    if args.dry_run:
        run_dry(simulator, args.n)
    else:
        r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
        try:
            r.ping()
            log.info("Redis connected at %s:%d", REDIS_HOST, REDIS_PORT)
        except redis.ConnectionError as exc:
            log.error("Cannot connect to Redis: %s", exc)
            sys.exit(1)

        run_streaming(simulator, r, args.rate)


if __name__ == "__main__":
    main()
