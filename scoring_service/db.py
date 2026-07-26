"""
scoring_service/db.py
----------------------
PostgreSQL helpers for the scoring service.
Manages transaction table creation, inserts, and ground-truth updates.
"""

import hashlib
import json
import logging
import os
from contextlib import contextmanager

import psycopg2
import psycopg2.extras

log = logging.getLogger(__name__)

DB_CONFIG = {
    "host": os.getenv("POSTGRES_HOST", "localhost"),
    "port": int(os.getenv("POSTGRES_PORT", 5432)),
    "dbname": os.getenv("POSTGRES_DB", "frauddb"),
    "user": os.getenv("POSTGRES_USER", "frauduser"),
    "password": os.getenv("POSTGRES_PASSWORD", "fraudpass"),
}

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS transactions (
    id              SERIAL PRIMARY KEY,
    tx_id           TEXT UNIQUE NOT NULL,
    timestamp       DOUBLE PRECISION NOT NULL,
    tx_count        INTEGER NOT NULL,
    features        JSONB NOT NULL,
    amount          FLOAT,
    fraud_score     FLOAT NOT NULL,
    is_fraud_pred   BOOLEAN NOT NULL,
    shap_values     JSONB,
    ground_truth    BOOLEAN,           -- NULL until "chargeback" arrives
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_tx_timestamp ON transactions (timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_tx_is_fraud  ON transactions (is_fraud_pred);
CREATE INDEX IF NOT EXISTS idx_tx_gt        ON transactions (ground_truth);
"""


def get_connection():
    return psycopg2.connect(**DB_CONFIG)


@contextmanager
def db_cursor(commit: bool = True):
    conn = get_connection()
    try:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            yield cur
        if commit:
            conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_schema():
    """Create the transactions table and indexes if they do not exist."""
    with db_cursor() as cur:
        cur.execute(CREATE_TABLE_SQL)
    log.info("Database schema initialised.")


def insert_transaction(tx: dict, score: float, is_fraud_pred: bool, shap_values: dict | None):
    """
    Persist a scored transaction.
    `ground_truth` is set to NULL — it will be backfilled later via update_ground_truth().
    """
    features = {k: tx[k] for k in tx if k.startswith("V") or k == "Amount"}
    sql = """
        INSERT INTO transactions
            (tx_id, timestamp, tx_count, features, amount, fraud_score,
             is_fraud_pred, shap_values, ground_truth)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, NULL)
        ON CONFLICT (tx_id) DO NOTHING;
    """
    with db_cursor() as cur:
        cur.execute(sql, (
            tx["tx_id"],
            float(tx["timestamp"]),
            int(tx["tx_count"]),
            json.dumps(features),
            float(tx.get("Amount", 0)),
            float(score),
            bool(is_fraud_pred),
            json.dumps(shap_values) if shap_values else None,
        ))


def update_ground_truth(tx_id: str, ground_truth: bool):
    """Backfill ground truth once the simulated 'chargeback delay' has elapsed."""
    sql = "UPDATE transactions SET ground_truth = %s WHERE tx_id = %s;"
    with db_cursor() as cur:
        cur.execute(sql, (ground_truth, tx_id))


def fetch_recent(limit: int = 100) -> list[dict]:
    """Return the N most recent transactions for the dashboard."""
    sql = """
        SELECT tx_id, timestamp, amount, fraud_score, is_fraud_pred,
               shap_values, ground_truth, created_at
        FROM transactions
        ORDER BY timestamp DESC
        LIMIT %s;
    """
    with db_cursor(commit=False) as cur:
        cur.execute(sql, (limit,))
        return [dict(row) for row in cur.fetchall()]


def fetch_metrics_window(window: int = 200) -> dict:
    """
    Compute rolling precision / recall / F1 over the last `window` transactions
    where ground_truth IS NOT NULL.
    Returns dict with tp, fp, fn, tn, precision, recall, f1, count.
    """
    sql = """
        SELECT is_fraud_pred, ground_truth
        FROM transactions
        WHERE ground_truth IS NOT NULL
        ORDER BY timestamp DESC
        LIMIT %s;
    """
    with db_cursor(commit=False) as cur:
        cur.execute(sql, (window,))
        rows = cur.fetchall()

    if not rows:
        return {"precision": 0, "recall": 0, "f1": 0, "count": 0}

    tp = sum(1 for r in rows if r["is_fraud_pred"] and r["ground_truth"])
    fp = sum(1 for r in rows if r["is_fraud_pred"] and not r["ground_truth"])
    fn = sum(1 for r in rows if not r["is_fraud_pred"] and r["ground_truth"])
    tn = sum(1 for r in rows if not r["is_fraud_pred"] and not r["ground_truth"])

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "count": len(rows),
    }


def fetch_score_history(last_n: int = 2000) -> list[float]:
    """Return fraud_score values for drift analysis."""
    sql = """
        SELECT fraud_score FROM transactions
        ORDER BY timestamp DESC LIMIT %s;
    """
    with db_cursor(commit=False) as cur:
        cur.execute(sql, (last_n,))
        return [row["fraud_score"] for row in cur.fetchall()]


def fetch_feature_sample(feature: str, last_n: int = 1000) -> list[float]:
    """Return recent values of a single feature for KS-drift testing."""
    sql = """
        SELECT (features->>%s)::float AS val
        FROM transactions
        ORDER BY timestamp DESC LIMIT %s;
    """
    with db_cursor(commit=False) as cur:
        cur.execute(sql, (feature, last_n))
        return [row["val"] for row in cur.fetchall() if row["val"] is not None]
