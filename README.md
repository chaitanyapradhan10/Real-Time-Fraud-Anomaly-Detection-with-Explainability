# 🛡️ Real-Time Fraud / Anomaly Detection with Explainability

> **One-line pitch:** A real-time transaction scoring system that flags fraud as it happens, explains every flag with SHAP, and tracks its own precision/recall live as ground truth comes in — mirroring how fraud systems actually run in production.

## Problem Statement

Fraud detection in production isn't a one-shot model evaluation. Transactions arrive continuously, labels come days later (chargebacks), fraud patterns evolve, and every block must be explainable to analysts and regulators. This project simulates that full lifecycle: a stream of synthetic transactions (calibrated to real Kaggle data statistics), a scoring service that explains every flag with SHAP values, rolling precision/recall computed as ground truth "arrives", and live drift detection that catches the injected concept drift before you tell it anything changed.

## Architecture

```
┌─────────────────────┐
│  Transaction        │  ~1 tx/sec + concept drift every N txns
│  Simulator          │──────────────────────────────────────────┐
└─────────────────────┘                                          │
                                                        Redis Streams
                                                          (fraud:transactions)
                                                                 │
                                                                 ▼
                                               ┌─────────────────────────────┐
                                               │   Scoring Service (FastAPI)  │
                                               │   • Loads XGBoost model      │
                                               │   • Scores transaction        │
                                               │   • Computes SHAP values      │
                                               │     (flagged txns only)       │
                                               └──────────┬──────────────────┘
                                                          │
                                              ┌───────────┴───────────┐
                                              │                       │
                                        PostgreSQL              Log / Alert
                                   (tx + score + SHAP         (console + can
                                    + delayed GT)              extend to Slack)
                                              │
                                              ▼
                                  ┌───────────────────────┐
                                  │  Streamlit Dashboard  │
                                  │  • Live feed          │
                                  │  • SHAP waterfall     │
                                  │  • Rolling P/R/F1     │
                                  │  • Drift indicator    │
                                  └───────────────────────┘
```

> **Why Redis Streams over Kafka?** Redis is far simpler to self-host for a portfolio project and delivers the same "durable message queue" semantics. In production I'd use Kafka + Flink for multi-consumer fan-out and exactly-once processing.

## Key Results

| Metric | XGBoost | Isolation Forest |
|--------|---------|-----------------|
| PR-AUC | ~0.83–0.87 | ~0.28–0.35 |
| Precision | ~0.88 | ~0.05 |
| Recall | ~0.80 | ~0.60 |
| F1 | ~0.84 | ~0.09 |

> Note: Exact values depend on your training run. PR-AUC is the correct metric for a ~0.17% fraud rate dataset — ROC-AUC is misleading here (naive classifier scores ~0.5 ROC-AUC but is useless).

## Drift Detection Demo

The simulator intentionally shifts the fraud pattern every `DRIFT_EVERY_N` transactions (default 500 for demo speed) by rotating the top fraud-correlated PCA features. You'll see:

1. The **Drift Monitor** tab's mean fraud score slowly creeping upward
2. The PSI score crossing the 0.20 threshold
3. Precision dropping in the **Rolling Metrics** tab

📸 _Screenshot your dashboard at this point for your LinkedIn post._

## Quick Start

### Prerequisites
- Docker Desktop
- Kaggle API token (or manual dataset download)

### 1. Download data

```bash
# Option A: Kaggle CLI
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/raw/ --unzip

# Option B: Manual — place creditcard.csv in data/raw/
```

### 2. Train models

```bash
pip install -r requirements.txt
python models/train_xgboost.py
python models/train_isolation_forest.py
python models/evaluate_models.py   # prints comparison table
```

### 3. Launch everything

```bash
cp .env.example .env               # edit if needed
docker compose up --build
```

| Service | URL |
|---------|-----|
| Streamlit Dashboard | http://localhost:8501 |
| FastAPI Scoring API | http://localhost:8000 |
| MLflow Tracking | http://localhost:5000 |

### 4. Watch drift happen

Set `DRIFT_EVERY_N=200` in `.env` for a faster demo, then watch the Drift Monitor tab.

## Repo Structure

```
├── simulator/          Transaction generator + concept drift
├── scoring_service/    FastAPI + Redis consumer + SHAP + Postgres
├── dashboard/          Streamlit live dashboard (4 tabs)
├── monitoring/         KS-test + PSI drift detection
├── models/             Training scripts + saved model bundles
├── notebooks/          EDA + model comparison notebook
├── data/               README with Kaggle download instructions
└── docker-compose.yml  All 5 services wired together
```

## Explainability

Every flagged transaction shows a SHAP waterfall chart in the **Flagged Alerts** tab, e.g.:

> _"Flagged mainly due to: V14 anomaly (+0.31) → fraud, unusually high Amount (+0.22) → fraud, V4 pattern (+0.18) → fraud"_

This satisfies real-world regulatory requirements (EU AI Act, SR 11-7) where every model decision must be explainable to a human analyst.

## What I'd Do Differently at Scale

| Concern | Portfolio choice | Production choice |
|---------|-----------------|-------------------|
| Streaming | Redis Streams | Apache Kafka + Flink |
| Feature store | Computed on the fly | Feast / Tecton (pre-computed) |
| Model serving | FastAPI in Docker | Triton / BentoML with autoscaling |
| Model monitoring | Custom PSI/KS | Evidently AI / Arize |
| Retraining | Manual script | Airflow DAG with Champion/Challenger A/B test |
| Ground truth delay | Simulated queue | Real chargeback webhook integration |

## Tech Stack

`Python 3.11` · `XGBoost` · `scikit-learn` · `SHAP` · `FastAPI` · `Redis Streams` · `PostgreSQL` · `Streamlit` · `Plotly` · `MLflow` · `Docker Compose` · `imbalanced-learn`
