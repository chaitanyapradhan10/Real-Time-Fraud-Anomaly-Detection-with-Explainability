"""
local_db.py
-----------
SQLite-backed replacement for scoring_service/db.py so the app
runs locally without PostgreSQL.
"""

import json
import logging
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

log = logging.getLogger(__name__)

DB_PATH = os.getenv("SQLITE_DB_PATH", "fraud_local.db")


def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS transactions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    tx_id           TEXT UNIQUE NOT NULL,
    timestamp       REAL NOT NULL,
    tx_count        INTEGER NOT NULL,
    features        TEXT NOT NULL,
    amount          REAL,
    fraud_score     REAL NOT NULL,
    is_fraud_pred   INTEGER NOT NULL,
    shap_values     TEXT,
    ground_truth    INTEGER,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_tx_timestamp ON transactions (timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_tx_is_fraud  ON transactions (is_fraud_pred);
CREATE INDEX IF NOT EXISTS idx_tx_gt        ON transactions (ground_truth);
"""


def init_schema():
    conn = get_connection()
    conn.executescript(CREATE_TABLE_SQL)
    conn.commit()
    conn.close()
    log.info("SQLite schema initialised at %s", DB_PATH)


def insert_transaction(tx: dict, score: float, is_fraud_pred: bool, shap_values: dict | None):
    features = {k: tx[k] for k in tx if k.startswith("V") or k == "Amount"}
    sql = """
        INSERT OR IGNORE INTO transactions
            (tx_id, timestamp, tx_count, features, amount, fraud_score,
             is_fraud_pred, shap_values, ground_truth)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL);
    """
    conn = get_connection()
    try:
        conn.execute(sql, (
            tx["tx_id"],
            float(tx["timestamp"]),
            int(tx["tx_count"]),
            json.dumps(features),
            float(tx.get("Amount", 0)),
            float(score),
            int(bool(is_fraud_pred)),
            json.dumps(shap_values) if shap_values else None,
        ))
        conn.commit()
    finally:
        conn.close()


def update_ground_truth(tx_id: str, ground_truth: bool):
    sql = "UPDATE transactions SET ground_truth = ? WHERE tx_id = ?;"
    conn = get_connection()
    try:
        conn.execute(sql, (int(ground_truth), tx_id))
        conn.commit()
    finally:
        conn.close()


def fetch_recent(limit: int = 100) -> list[dict]:
    sql = """
        SELECT tx_id, timestamp, amount, fraud_score, is_fraud_pred,
               shap_values, ground_truth, created_at
        FROM transactions
        ORDER BY timestamp DESC
        LIMIT ?;
    """
    conn = get_connection()
    try:
        rows = conn.execute(sql, (limit,)).fetchall()
        result = []
        for row in rows:
            d = dict(row)
            d["is_fraud_pred"] = bool(d["is_fraud_pred"])
            if d["ground_truth"] is not None:
                d["ground_truth"] = bool(d["ground_truth"])
            result.append(d)
        return result
    finally:
        conn.close()


def fetch_metrics_window(window: int = 200) -> dict:
    sql = """
        SELECT is_fraud_pred, ground_truth
        FROM transactions
        WHERE ground_truth IS NOT NULL
        ORDER BY timestamp DESC
        LIMIT ?;
    """
    conn = get_connection()
    try:
        rows = conn.execute(sql, (window,)).fetchall()
    finally:
        conn.close()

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
    sql = """
        SELECT fraud_score FROM transactions
        ORDER BY timestamp DESC LIMIT ?;
    """
    conn = get_connection()
    try:
        rows = conn.execute(sql, (last_n,)).fetchall()
        return [row["fraud_score"] for row in rows]
    finally:
        conn.close()


def fetch_feature_sample(feature: str, last_n: int = 1000) -> list[float]:
    sql = """
        SELECT features FROM transactions
        ORDER BY timestamp DESC LIMIT ?;
    """
    conn = get_connection()
    try:
        rows = conn.execute(sql, (last_n,)).fetchall()
        vals = []
        for row in rows:
            feats = json.loads(row["features"])
            v = feats.get(feature)
            if v is not None:
                vals.append(float(v))
        return vals
    finally:
        conn.close()
