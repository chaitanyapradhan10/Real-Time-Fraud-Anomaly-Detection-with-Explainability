"""
local_scoring_server.py
------------------------
Standalone local scoring server that runs WITHOUT Docker/Redis/PostgreSQL.
Uses:
  - fakeredis  (in-process Redis replacement)
  - SQLite     (local DB instead of PostgreSQL)
  - XGBoost model from models/saved_models/

Run with:
    python local_scoring_server.py

Then open:
  - API docs:   http://localhost:8000/docs
  - Dashboard:  run `python local_dashboard.py` in another terminal
"""

import json
import logging
import os
import sys
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import fakeredis
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# ── Patch the import so scoring_service.db uses our local SQLite version ──────
# We monkey-patch sys.modules so imports in app work with our SQLite backend
sys.path.insert(0, str(Path(__file__).parent))

# Import our SQLite-based DB
import local_db as _local_db

# Create a fake 'scoring_service.db' module backed by SQLite
import types
_fake_db_mod = types.ModuleType("scoring_service.db")
for _name in ["init_schema", "insert_transaction", "update_ground_truth",
              "fetch_recent", "fetch_metrics_window", "fetch_score_history",
              "fetch_feature_sample"]:
    setattr(_fake_db_mod, _name, getattr(_local_db, _name))
sys.modules["scoring_service.db"] = _fake_db_mod

# Now import the SHAP explainer (it doesn't need Redis/PG)
from scoring_service.shap_explainer import SHAPExplainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger(__name__)

# ─── Configuration ─────────────────────────────────────────────────────────────
REDIS_STREAM  = "fraud:transactions"
REDIS_GROUP   = "scoring_group"
REDIS_CONSUMER = "scorer_1"

MODEL_TYPE = os.getenv("MODEL_TYPE", "xgboost").lower()
MODEL_PATHS = {
    "xgboost":          "models/saved_models/xgboost_model.pkl",
    "isolation_forest": "models/saved_models/isolation_forest.pkl",
}
GROUND_TRUTH_DELAY = int(os.getenv("GROUND_TRUTH_DELAY", 50))

# ─── Shared state ──────────────────────────────────────────────────────────────
_gt_queue: deque = deque()
_gt_lock  = threading.Lock()
explainer: Optional[SHAPExplainer] = None

# Global fakeredis server (shared between server + simulator)
_fake_redis_server = fakeredis.FakeServer()


def get_fake_redis():
    return fakeredis.FakeRedis(server=_fake_redis_server, decode_responses=True)


# ─── Pydantic schemas ──────────────────────────────────────────────────────────
class Transaction(BaseModel):
    tx_id: str
    timestamp: float
    tx_count: int = 0
    is_fraud_actual: int = -1
    V1: float = 0.0;  V2: float = 0.0;  V3: float = 0.0;  V4: float = 0.0
    V5: float = 0.0;  V6: float = 0.0;  V7: float = 0.0;  V8: float = 0.0
    V9: float = 0.0;  V10: float = 0.0; V11: float = 0.0; V12: float = 0.0
    V13: float = 0.0; V14: float = 0.0; V15: float = 0.0; V16: float = 0.0
    V17: float = 0.0; V18: float = 0.0; V19: float = 0.0; V20: float = 0.0
    V21: float = 0.0; V22: float = 0.0; V23: float = 0.0; V24: float = 0.0
    V25: float = 0.0; V26: float = 0.0; V27: float = 0.0; V28: float = 0.0
    Amount: float = 0.0


class ScoreResponse(BaseModel):
    tx_id: str
    fraud_score: float
    is_fraud: bool
    shap_explanation: dict


# ─── App lifecycle ─────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global explainer
    log.info("Initialising SQLite schema …")
    _local_db.init_schema()

    model_path = MODEL_PATHS.get(MODEL_TYPE)
    if not Path(model_path).exists():
        log.error("Model not found at %s. Cannot start.", model_path)
        sys.exit(1)

    log.info("Loading %s model from %s …", MODEL_TYPE, model_path)
    explainer = SHAPExplainer(model_path=model_path, model_type=MODEL_TYPE)

    log.info("Starting background stream consumer …")
    t = threading.Thread(target=_consume_stream, daemon=True)
    t.start()

    log.info("Starting background transaction simulator …")
    t2 = threading.Thread(target=_run_simulator, daemon=True)
    t2.start()

    yield
    log.info("Shutting down local scoring service.")


app = FastAPI(
    title="Fraud Scoring Service (Local)",
    description="Real-time transaction fraud scoring with SHAP explainability — local SQLite mode",
    version="1.0.0",
    lifespan=lifespan,
)


# ─── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "model_type": MODEL_TYPE, "mode": "local-sqlite"}


@app.post("/clear-data")
def clear_data():
    """Clear all transactions from the SQLite database."""
    conn = _local_db.get_connection()
    try:
        conn.execute("DELETE FROM transactions;")
        conn.commit()
    finally:
        conn.close()
    return {"status": "success", "message": "Database cleared."}



@app.post("/score", response_model=ScoreResponse)
def score_transaction(tx: Transaction):
    if explainer is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")
    tx_dict = tx.model_dump()
    fraud_score = explainer.score(tx_dict)
    is_fraud = explainer.is_fraud(fraud_score)
    shap_info = explainer.explain(tx_dict) if is_fraud else {}
    _local_db.insert_transaction(tx_dict, fraud_score, is_fraud, shap_info)
    _enqueue_ground_truth(tx.tx_id, bool(tx.is_fraud_actual))
    return ScoreResponse(
        tx_id=tx.tx_id,
        fraud_score=round(fraud_score, 4),
        is_fraud=is_fraud,
        shap_explanation=shap_info,
    )


@app.get("/recent")
def get_recent(limit: int = 50):
    return _local_db.fetch_recent(limit)


@app.get("/metrics")
def get_metrics(window: int = 200):
    return _local_db.fetch_metrics_window(window)


@app.get("/score_history")
def get_score_history(last_n: int = 2000):
    return {"scores": _local_db.fetch_score_history(last_n)}


@app.post("/upload-data")
def upload_data(txs: list[Transaction]):
    """Allow uploading a batch of transactions for testing/analysis."""
    if explainer is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")
    
    scored_results = []
    for tx in txs:
        tx_dict = tx.model_dump()
        fraud_score = explainer.score(tx_dict)
        is_fraud = explainer.is_fraud(fraud_score)
        shap_info = explainer.explain(tx_dict) if is_fraud else {}
        _local_db.insert_transaction(tx_dict, fraud_score, is_fraud, shap_info)
        _local_db.update_ground_truth(tx.tx_id, bool(tx.is_fraud_actual))
        scored_results.append({
            "tx_id": tx.tx_id,
            "fraud_score": round(fraud_score, 4),
            "is_fraud": is_fraud,
            "shap_explanation": shap_info
        })
    return {"status": "success", "processed_count": len(txs), "results": scored_results}



# ─── Ground-truth helpers ──────────────────────────────────────────────────────
def _enqueue_ground_truth(tx_id: str, is_fraud: bool):
    with _gt_lock:
        _gt_queue.append((tx_id, is_fraud))


def _maybe_flush_ground_truth():
    with _gt_lock:
        if len(_gt_queue) >= GROUND_TRUTH_DELAY:
            tx_id, is_fraud = _gt_queue.popleft()
            _local_db.update_ground_truth(tx_id, is_fraud)


# ─── Fakeredis consumer ────────────────────────────────────────────────────────
def _consume_stream():
    r = get_fake_redis()
    try:
        r.xgroup_create(REDIS_STREAM, REDIS_GROUP, id="0", mkstream=True)
    except Exception:
        pass

    log.info("Fakeredis consumer started.")
    while True:
        try:
            messages = r.xreadgroup(
                REDIS_GROUP, REDIS_CONSUMER,
                {REDIS_STREAM: ">"},
                count=10,
                block=2000,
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
                        log.error("Error processing msg %s: %s", msg_id, exc)
        except Exception as exc:
            log.error("Consumer error: %s", exc)
            time.sleep(1)


def _cast(key: str, value: str):
    if key == "tx_id":
        return value
    if key in ("is_fraud_actual", "tx_count"):
        return int(value)
    try:
        return float(value)
    except ValueError:
        return value


def _process_transaction(tx: dict):
    fraud_score = explainer.score(tx)
    is_fraud = explainer.is_fraud(fraud_score)
    shap_info = {}
    if is_fraud:
        shap_info = explainer.explain(tx)
        log.warning(
            "🚨 FRAUD | tx_id=%s | score=%.4f | top=%s",
            tx.get("tx_id"), fraud_score,
            [f["feature"] for f in shap_info.get("top_features", [])[:3]],
        )
    else:
        if int(tx.get("tx_count", 0)) % 50 == 0:
            log.info("✓ tx #%s | score=%.4f", tx.get("tx_count"), fraud_score)

    _local_db.insert_transaction(tx, fraud_score, is_fraud, shap_info)
    _enqueue_ground_truth(str(tx.get("tx_id", "")), bool(tx.get("is_fraud_actual", 0)))
    _maybe_flush_ground_truth()


# ─── Built-in simulator (uses fakeredis) ──────────────────────────────────────
def _run_simulator():
    """Generate synthetic transactions and push to the fakeredis stream."""
    import uuid
    import numpy as np
    import pandas as pd

    data_path = "data/raw/creditcard.csv"
    if not Path(data_path).exists():
        log.warning("creditcard.csv not found — simulator disabled.")
        return

    log.info("Simulator: loading dataset from %s …", data_path)
    df = pd.read_csv(data_path)
    feature_cols = [f"V{i}" for i in range(1, 29)] + ["Amount"]
    fraud_df  = df[df["Class"] == 1][feature_cols].values
    legit_df  = df[df["Class"] == 0][feature_cols].values
    fraud_rate = len(fraud_df) / len(df)
    log.info("Simulator ready. Fraud rate=%.4f%%. Streaming at 2 tx/s …", fraud_rate * 100)

    r = get_fake_redis()
    tx_count = 0
    while True:
        t0 = time.monotonic()
        is_fraud = np.random.random() < fraud_rate
        pool = fraud_df if is_fraud else legit_df
        base  = pool[np.random.randint(len(pool))]
        noise = np.random.normal(0, 0.05, size=len(feature_cols))
        feats = base + noise
        feats[-1] = max(0.0, feats[-1])  # Amount ≥ 0

        tx_count += 1
        record = {
            "tx_id":           str(uuid.uuid4()),
            "timestamp":       str(time.time()),
            "tx_count":        str(tx_count),
            "is_fraud_actual": str(int(is_fraud)),
        }
        for i, col in enumerate(feature_cols):
            record[col] = str(round(float(feats[i]), 6))

        r.xadd(REDIS_STREAM, record, maxlen=50_000, approximate=True)
        elapsed = time.monotonic() - t0
        time.sleep(max(0.0, 0.5 - elapsed))   # 2 tx/sec


if __name__ == "__main__":
    log.info("=" * 60)
    log.info("  Fraud Detection — LOCAL MODE (SQLite + fakeredis)")
    log.info("  API docs:  http://localhost:8000/docs")
    log.info("  Dashboard: run `streamlit run local_dashboard.py`")
    log.info("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
