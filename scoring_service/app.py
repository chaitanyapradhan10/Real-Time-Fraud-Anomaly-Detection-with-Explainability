"""
scoring_service/app.py
-----------------------
FastAPI scoring service with:
  - POST /score  — synchronous single-transaction scoring
  - GET /health  — liveness probe
  - Background thread that consumes from Redis Stream, scores each
    transaction, writes to Postgres, and simulates ground-truth backfill
    after a configurable delay.
"""

import json
import logging
import os
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import Optional

import redis
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from scoring_service.db import (
    fetch_metrics_window,
    fetch_recent,
    fetch_score_history,
    init_schema,
    insert_transaction,
    update_ground_truth,
)
from scoring_service.shap_explainer import SHAPExplainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger(__name__)

# ─── Configuration ────────────────────────────────────────────────────────────
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_STREAM = os.getenv("REDIS_STREAM", "fraud:transactions")
REDIS_GROUP = os.getenv("REDIS_GROUP", "scoring_group")
REDIS_CONSUMER = os.getenv("REDIS_CONSUMER", "scorer_1")

MODEL_TYPE = os.getenv("MODEL_TYPE", "xgboost").lower()
MODEL_PATHS = {
    "xgboost": os.getenv("XGB_MODEL_PATH", "models/saved_models/xgboost_model.pkl"),
    "isolation_forest": os.getenv("IF_MODEL_PATH", "models/saved_models/isolation_forest.pkl"),
}

# How many transactions to wait before "revealing" ground truth (chargeback delay)
GROUND_TRUTH_DELAY = int(os.getenv("GROUND_TRUTH_DELAY", 100))

# ─── In-memory queue to track pending ground-truth backfills ──────────────────
# Stores (tx_id, is_fraud_actual) tuples in insertion order
_gt_queue: deque = deque()
_gt_lock = threading.Lock()

# ─── Global model handle ──────────────────────────────────────────────────────
explainer: Optional[SHAPExplainer] = None


# ─── Pydantic schema ──────────────────────────────────────────────────────────
class Transaction(BaseModel):
    tx_id: str
    timestamp: float
    tx_count: int = 0
    is_fraud_actual: int = -1  # -1 means unknown (live scoring path)
    V1: float = 0.0
    V2: float = 0.0
    V3: float = 0.0
    V4: float = 0.0
    V5: float = 0.0
    V6: float = 0.0
    V7: float = 0.0
    V8: float = 0.0
    V9: float = 0.0
    V10: float = 0.0
    V11: float = 0.0
    V12: float = 0.0
    V13: float = 0.0
    V14: float = 0.0
    V15: float = 0.0
    V16: float = 0.0
    V17: float = 0.0
    V18: float = 0.0
    V19: float = 0.0
    V20: float = 0.0
    V21: float = 0.0
    V22: float = 0.0
    V23: float = 0.0
    V24: float = 0.0
    V25: float = 0.0
    V26: float = 0.0
    V27: float = 0.0
    V28: float = 0.0
    Amount: float = 0.0


class ScoreResponse(BaseModel):
    tx_id: str
    fraud_score: float
    is_fraud: bool
    shap_explanation: dict


# ─── App lifecycle ────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global explainer
    log.info("Initialising database schema …")
    init_schema()

    model_path = MODEL_PATHS.get(MODEL_TYPE)
    if model_path is None:
        raise ValueError(f"Unknown MODEL_TYPE: {MODEL_TYPE}")
    log.info("Loading %s model from %s …", MODEL_TYPE, model_path)
    explainer = SHAPExplainer(model_path=model_path, model_type=MODEL_TYPE)

    log.info("Starting Redis stream consumer thread …")
    t = threading.Thread(target=_consume_stream, daemon=True)
    t.start()

    yield  # app runs here

    log.info("Shutting down scoring service.")


app = FastAPI(
    title="Fraud Scoring Service",
    description="Real-time transaction fraud scoring with SHAP explainability",
    version="1.0.0",
    lifespan=lifespan,
)


# ─── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "model_type": MODEL_TYPE}


@app.post("/score", response_model=ScoreResponse)
def score_transaction(tx: Transaction):
    """Score a single transaction synchronously."""
    if explainer is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")
    tx_dict = tx.model_dump()
    fraud_score = explainer.score(tx_dict)
    is_fraud = explainer.is_fraud(fraud_score)
    shap_info = explainer.explain(tx_dict) if is_fraud else {}
    insert_transaction(tx_dict, fraud_score, is_fraud, shap_info)
    _enqueue_ground_truth(tx.tx_id, bool(tx.is_fraud_actual))
    return ScoreResponse(
        tx_id=tx.tx_id,
        fraud_score=round(fraud_score, 4),
        is_fraud=is_fraud,
        shap_explanation=shap_info,
    )


@app.get("/recent")
def get_recent(limit: int = 50):
    return fetch_recent(limit)


@app.get("/metrics")
def get_metrics(window: int = 200):
    return fetch_metrics_window(window)


@app.get("/score_history")
def get_score_history(last_n: int = 2000):
    return {"scores": fetch_score_history(last_n)}


# ─── Ground-truth backfill helpers ───────────────────────────────────────────
def _enqueue_ground_truth(tx_id: str, is_fraud: bool):
    with _gt_lock:
        _gt_queue.append((tx_id, is_fraud))


def _maybe_flush_ground_truth():
    """
    Reveal ground truth for the oldest transaction once the queue is long enough
    (simulates chargeback delay = GROUND_TRUTH_DELAY transactions).
    """
    with _gt_lock:
        if len(_gt_queue) >= GROUND_TRUTH_DELAY:
            tx_id, is_fraud = _gt_queue.popleft()
            update_ground_truth(tx_id, is_fraud)


# ─── Redis Stream consumer ────────────────────────────────────────────────────
def _consume_stream():
    """
    Background thread:
    1. Creates the Redis consumer group (idempotent).
    2. Reads messages from the stream.
    3. Scores each transaction and writes to Postgres.
    4. Acknowledges the message.
    5. Triggers ground-truth backfill.
    """
    r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)

    # Create consumer group (OK if already exists)
    try:
        r.xgroup_create(REDIS_STREAM, REDIS_GROUP, id="0", mkstream=True)
        log.info("Created consumer group '%s' on stream '%s'.", REDIS_GROUP, REDIS_STREAM)
    except redis.exceptions.ResponseError as e:
        if "BUSYGROUP" in str(e):
            log.info("Consumer group already exists — resuming.")
        else:
            raise

    log.info("Consumer thread started. Waiting for transactions …")
    while True:
        try:
            messages = r.xreadgroup(
                REDIS_GROUP, REDIS_CONSUMER,
                {REDIS_STREAM: ">"},
                count=10,
                block=2000,  # ms
            )
            if not messages:
                continue

            for _stream, entries in messages:
                for msg_id, fields in entries:
                    try:
                        tx_dict = {k: _cast(k, v) for k, v in fields.items()}
                        _process_transaction(tx_dict)
                        r.xack(REDIS_STREAM, REDIS_GROUP, msg_id)
                    except Exception as exc:
                        log.error("Error processing message %s: %s", msg_id, exc)

        except redis.ConnectionError as exc:
            log.warning("Redis connection lost: %s — retrying in 5s …", exc)
            time.sleep(5)
        except Exception as exc:
            log.error("Consumer error: %s", exc)
            time.sleep(1)


def _cast(key: str, value: str):
    """Cast Redis string values to appropriate Python types."""
    if key in ("tx_id",):
        return value
    if key in ("is_fraud_actual", "tx_count"):
        return int(value)
    try:
        return float(value)
    except ValueError:
        return value


def _process_transaction(tx: dict):
    """Score one transaction and persist it."""
    fraud_score = explainer.score(tx)
    is_fraud = explainer.is_fraud(fraud_score)

    shap_info = {}
    if is_fraud:
        shap_info = explainer.explain(tx)
        log.warning(
            "🚨 FRAUD FLAGGED | tx_id=%s | score=%.4f | top=%s",
            tx.get("tx_id"), fraud_score,
            [f['feature'] for f in shap_info.get('top_features', [])[:3]],
        )
    else:
        if int(tx.get("tx_count", 0)) % 100 == 0:
            log.info("✓ tx #%s | score=%.4f", tx.get("tx_count"), fraud_score)

    insert_transaction(tx, fraud_score, is_fraud, shap_info)
    _enqueue_ground_truth(str(tx.get("tx_id", "")), bool(tx.get("is_fraud_actual", 0)))
    _maybe_flush_ground_truth()


if __name__ == "__main__":
    uvicorn.run("scoring_service.app:app", host="0.0.0.0", port=8000, reload=False)
