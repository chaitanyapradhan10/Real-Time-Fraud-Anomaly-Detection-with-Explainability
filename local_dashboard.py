"""
local_dashboard.py
-------------------
Streamlit dashboard for local mode — connects to local_scoring_server.py.

Run with:
    streamlit run local_dashboard.py
"""

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

SCORING_URL       = os.getenv("SCORING_SERVICE_URL", "http://localhost:8000")
REFRESH_INTERVAL  = int(os.getenv("REFRESH_INTERVAL_SECONDS", 3))
ROLLING_WINDOW    = int(os.getenv("ROLLING_WINDOW", 200))

st.set_page_config(
    page_title="Fraud Detection Monitor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background: linear-gradient(135deg, #0a0e1a 0%, #0f1624 50%, #0a1520 100%); color: #e2e8f0; }

    .metric-card {
        background: linear-gradient(135deg, #1a2035 0%, #1e2847 100%);
        border-radius: 16px;
        padding: 20px 24px;
        border: 1px solid rgba(139,92,246,0.2);
        box-shadow: 0 4px 24px rgba(0,0,0,0.3);
        margin-bottom: 12px;
    }

    /* KPI numbers */
    [data-testid="stMetricValue"] { font-size: 2rem !important; font-weight: 700; color: #a78bfa; }
    [data-testid="stMetricLabel"] { color: #94a3b8; font-weight: 500; }

    .fraud-badge {
        background: rgba(239,68,68,0.15);
        border: 1px solid #ef4444;
        color: #ef4444;
        padding: 3px 12px;
        border-radius: 20px;
        font-size: 0.78em;
        font-weight: 600;
    }
    .legit-badge {
        background: rgba(16,185,129,0.15);
        border: 1px solid #10b981;
        color: #10b981;
        padding: 3px 12px;
        border-radius: 20px;
        font-size: 0.78em;
        font-weight: 600;
    }

    h1 { background: linear-gradient(90deg,#a78bfa,#60a5fa); -webkit-background-clip:text; -webkit-text-fill-color:transparent; font-weight:800; font-size:2.2rem; }
    h2, h3 { color: #c4b5fd; font-weight: 600; }

    .drift-alert {
        background: rgba(239,68,68,0.1);
        border: 2px solid #ef4444;
        border-radius: 12px;
        padding: 16px;
        margin: 12px 0;
        color: #fca5a5;
    }
    .drift-ok {
        background: rgba(16,185,129,0.1);
        border: 2px solid #10b981;
        border-radius: 12px;
        padding: 16px;
        margin: 12px 0;
        color: #6ee7b7;
    }

    /* Sidebar */
    [data-testid="stSidebar"] { background: linear-gradient(180deg,#0f1624,#1a2035); border-right: 1px solid rgba(139,92,246,0.15); }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { background: rgba(30,40,70,0.5); border-radius: 12px; padding: 4px; gap: 4px; }
    .stTabs [data-baseweb="tab"] { border-radius: 8px; padding: 8px 20px; color: #94a3b8; }
    .stTabs [aria-selected="true"] { background: linear-gradient(135deg,#7c3aed,#2563eb) !important; color: white !important; }

    /* Dataframe */
    [data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }

    /* Expander */
    .streamlit-expanderHeader { background: rgba(30,40,70,0.6) !important; border-radius: 10px !important; }

    /* Buttons */
    .stButton button {
        background: linear-gradient(135deg,#7c3aed,#2563eb);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 8px 20px;
        font-weight: 600;
        transition: opacity 0.2s;
    }
    .stButton button:hover { opacity: 0.85; }
</style>
""", unsafe_allow_html=True)


# ─── Data fetchers ─────────────────────────────────────────────────────────────
@st.cache_data(ttl=REFRESH_INTERVAL)
def fetch_recent(limit: int = 200) -> pd.DataFrame:
    try:
        r = requests.get(f"{SCORING_URL}/recent?limit={limit}", timeout=5)
        r.raise_for_status()
        data = r.json()
        if not data:
            return pd.DataFrame()
        df = pd.DataFrame(data)
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
        try:
            df["timestamp"] = df["timestamp"].dt.tz_convert("Asia/Kolkata")
        except Exception:
            pass
        return df
    except Exception as e:
        st.warning(f"⚠️ Cannot reach scoring service: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=REFRESH_INTERVAL)
def fetch_metrics() -> dict:
    try:
        r = requests.get(f"{SCORING_URL}/metrics?window={ROLLING_WINDOW}", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception:
        return {}


@st.cache_data(ttl=REFRESH_INTERVAL)
def fetch_score_history() -> list:
    try:
        r = requests.get(f"{SCORING_URL}/score_history?last_n=2000", timeout=5)
        r.raise_for_status()
        return r.json().get("scores", [])
    except Exception:
        return []


def check_health() -> bool:
    try:
        r = requests.get(f"{SCORING_URL}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


# ─── SHAP chart ────────────────────────────────────────────────────────────────
def shap_waterfall_chart(shap_info: dict):
    top = shap_info.get("top_features", [])
    if not top:
        return None
    features = [f["feature"] for f in top]
    values   = [f["shap_value"] for f in top]
    colors   = ["#ef4444" if v > 0 else "#10b981" for v in values]

    fig = go.Figure(go.Bar(
        x=values, y=features, orientation="h",
        marker_color=colors,
        text=[f"{v:+.4f}" for v in values],
        textposition="outside",
    ))
    fig.update_layout(
        title="SHAP Feature Contributions",
        xaxis_title="SHAP Value",
        yaxis=dict(autorange="reversed"),
        plot_bgcolor="rgba(20,30,55,0.8)",
        paper_bgcolor="rgba(20,30,55,0.0)",
        font=dict(color="#e2e8f0", family="Inter"),
        height=300,
        margin=dict(l=10, r=40, t=40, b=10),
    )
    return fig


# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ Fraud Monitor")
    st.markdown("---")

    healthy = check_health()
    if healthy:
        st.success("✅ Scoring service **online**")
    else:
        st.error("❌ Scoring service **offline**\n\nRun: `python local_scoring_server.py`")

    st.markdown("**Configuration**")
    st.caption(f"Rolling window: **{ROLLING_WINDOW}** txns")
    st.caption(f"Refresh: every **{REFRESH_INTERVAL}s**")
    st.caption(f"Mode: **Local / SQLite**")
    st.markdown("---")

    auto_refresh = st.checkbox("Auto-refresh", value=True)
    if st.button("🔄 Refresh now"):
        st.cache_data.clear()
        st.rerun()

    if st.button("🗑️ Clear Live Feed"):
        try:
            res = requests.post(f"{SCORING_URL}/clear-data", timeout=5)
            if res.status_code == 200:
                st.success("Database cleared!")
                st.cache_data.clear()
                st.rerun()
            else:
                st.error("Failed to clear database.")
        except Exception as e:
            st.error(f"Error: {e}")

    st.markdown("---")
    st.markdown("**Upload Test Data**")
    uploaded_file = st.file_uploader("Upload CSV transactions", type=["csv"])
    if uploaded_file is not None:
        try:
            up_df = pd.read_csv(uploaded_file)
            
            # 1. Clean rows: Drop rows that are completely empty
            up_df = up_df.dropna(how="all")
            
            if not up_df.empty:
                # 2. Add missing required columns with default values or generation
                import uuid
                if "tx_id" not in up_df.columns:
                    up_df["tx_id"] = [str(uuid.uuid4()) for _ in range(len(up_df))]
                else:
                    up_df["tx_id"] = up_df["tx_id"].fillna(value=lambda: str(uuid.uuid4()))
                
                if "timestamp" not in up_df.columns:
                    up_df["timestamp"] = time.time()
                else:
                    up_df["timestamp"] = up_df["timestamp"].fillna(time.time())
                
                if "Amount" not in up_df.columns:
                    up_df["Amount"] = 0.0
                else:
                    up_df["Amount"] = pd.to_numeric(up_df["Amount"], errors="coerce").fillna(0.0)

                if "is_fraud_actual" not in up_df.columns:
                    up_df["is_fraud_actual"] = -1
                else:
                    up_df["is_fraud_actual"] = pd.to_numeric(up_df["is_fraud_actual"], errors="coerce").fillna(-1).astype(int)

                if "tx_count" not in up_df.columns:
                    up_df["tx_count"] = 0
                else:
                    up_df["tx_count"] = pd.to_numeric(up_df["tx_count"], errors="coerce").fillna(0).astype(int)

                # Generate features V1 to V28 if missing, impute with 0.0 if NaN
                for i in range(1, 29):
                    col = f"V{i}"
                    if col not in up_df.columns:
                        up_df[col] = 0.0
                    else:
                        up_df[col] = pd.to_numeric(up_df[col], errors="coerce").fillna(0.0)

                # Ensure order and select only needed columns
                feature_cols = ["tx_id", "timestamp", "tx_count", "is_fraud_actual"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
                up_df = up_df[feature_cols]

                if st.button("🚀 Score Uploaded Data"):
                    payload = up_df.to_dict(orient="records")
                    with st.spinner("Processing batch scoring..."):
                        res = requests.post(f"{SCORING_URL}/upload-data", json=payload, timeout=30)
                        if res.status_code == 200:
                            st.success(f"Successfully processed {res.json()['processed_count']} transactions!")
                            st.cache_data.clear()
                            st.rerun()
                        else:
                            st.error(f"Failed to process: {res.text}")
            else:
                st.error("The uploaded CSV file is empty.")
        except Exception as e:
            st.error(f"Error parsing file: {e}")




# ─── Header ────────────────────────────────────────────────────────────────────
st.title("🛡️ Real-Time Fraud Detection Dashboard")
st.caption(f"Last updated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')} | Local Mode")

# Fetch data
df      = fetch_recent(200)
metrics = fetch_metrics()
scores  = fetch_score_history()

# ─── KPI row ──────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
total    = len(df)
flagged  = int(df["is_fraud_pred"].sum()) if not df.empty and "is_fraud_pred" in df.columns else 0
flag_rate = (flagged / total * 100) if total > 0 else 0.0

k1.metric("Transactions", f"{total:,}", help="Recent 200")
k2.metric("Fraud Flags 🚨", f"{flagged}", delta=f"{flag_rate:.2f}% rate")
k3.metric("Precision", f"{metrics.get('precision', 0):.1%}" if metrics else "—")
k4.metric("Recall",    f"{metrics.get('recall', 0):.1%}"    if metrics else "—")
k5.metric("F1 Score",  f"{metrics.get('f1', 0):.1%}"        if metrics else "—")

st.markdown("---")

# ─── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Live Feed", "🚨 Fraud Alerts", "📈 Rolling Metrics", "🔍 Drift Monitor"
])


# ── Tab 1: Live Feed ───────────────────────────────────────────────────────────
with tab1:
    st.subheader("Recent Transactions")
    if df.empty:
        st.info("⏳ Waiting for transactions to stream in… (scoring server must be running)")
    else:
        disp = df[["tx_id", "timestamp", "amount", "fraud_score", "is_fraud_pred", "ground_truth"]].copy()
        disp = disp.rename(columns={
            "tx_id": "Transaction ID", "timestamp": "Time", "amount": "Amount",
            "fraud_score": "Score", "is_fraud_pred": "Flagged", "ground_truth": "Ground Truth",
        })
        disp["Flagged"]      = disp["Flagged"].map({True: "🚨 Fraud", False: "✅ Legit"})
        disp["Ground Truth"] = disp["Ground Truth"].map({True: "🚨 Fraud", False: "✅ Legit", None: "⏳ Pending"})
        disp["Amount"]       = disp["Amount"].apply(lambda x: f"€{x:,.2f}" if x else "—")
        disp["Score"]        = disp["Score"].apply(lambda x: f"{x:.4f}")
        disp["Time"]         = disp["Time"].apply(
            lambda x: x.strftime("%H:%M:%S") if hasattr(x, "strftime") else str(x)
        )
        st.dataframe(disp.head(50), use_container_width=True, hide_index=True)

        # Score distribution histogram
        fig_hist = px.histogram(
            df, x="fraud_score", nbins=40,
            title="Fraud Score Distribution (recent 200 transactions)",
            color_discrete_sequence=["#7c3aed"],
        )
        fig_hist.update_layout(
            plot_bgcolor="rgba(20,30,55,0.8)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0", family="Inter"),
            xaxis_title="Fraud Score", yaxis_title="Count",
        )
        st.plotly_chart(fig_hist, use_container_width=True)


# ── Tab 2: Fraud Alerts ────────────────────────────────────────────────────────
with tab2:
    st.subheader("🚨 Fraud Alerts")
    if df.empty:
        st.info("No data yet.")
    else:
        fraud_df = df[df["is_fraud_pred"] == True].copy()
        if fraud_df.empty:
            st.success("✅ No fraud flagged in the recent window.")
        else:
            st.markdown(f"**{len(fraud_df)} fraud transaction(s)** flagged in last 200 scored:")
            for _, row in fraud_df.head(20).iterrows():
                ts_str = row["timestamp"].strftime("%H:%M:%S") if hasattr(row["timestamp"], "strftime") else str(row["timestamp"])
                with st.expander(
                    f"🚨 `{str(row['tx_id'])[:16]}…` | Score: {row['fraud_score']:.4f} | €{row.get('amount', 0):,.2f} | {ts_str}"
                ):
                    col_a, col_b = st.columns([2, 1])
                    with col_a:
                        shap_raw = row.get("shap_values")
                        if shap_raw:
                            shap_info = json.loads(shap_raw) if isinstance(shap_raw, str) else shap_raw
                            fig = shap_waterfall_chart(shap_info)
                            if fig:
                                st.plotly_chart(fig, use_container_width=True)
                                top = shap_info.get("top_features", [])
                                if top:
                                    readable = ", ".join(
                                        f"{f['feature']} ({f['direction']}, {f['shap_value']:+.3f})"
                                        for f in top[:3]
                                    )
                                    st.caption(f"**Flagged mainly due to:** {readable}")
                        else:
                            st.caption("SHAP values not available.")
                    with col_b:
                        st.markdown("**Transaction Details**")
                        st.markdown(f"- **Score:** `{row['fraud_score']:.4f}`")
                        gt = row.get("ground_truth")
                        if gt is True:
                            st.markdown("- **Ground truth:** 🚨 Confirmed fraud")
                        elif gt is False:
                            st.markdown("- **Ground truth:** ✅ False positive")
                        else:
                            st.markdown("- **Ground truth:** ⏳ Pending chargeback")


# ── Tab 3: Rolling Metrics ─────────────────────────────────────────────────────
with tab3:
    st.subheader("📈 Rolling Precision / Recall / F1")
    st.caption(
        f"Computed over the last **{ROLLING_WINDOW}** transactions with known ground truth. "
        "Ground truth is revealed with a ~50-transaction simulated delay."
    )
    if metrics and metrics.get("count", 0) > 0:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Precision", f"{metrics['precision']:.1%}")
        c2.metric("Recall",    f"{metrics['recall']:.1%}")
        c3.metric("F1",        f"{metrics['f1']:.1%}")
        c4.metric("Evaluated", f"{metrics['count']:,} txns")

        cm_data = {
            "": ["Actual Fraud", "Actual Legit"],
            "Predicted Fraud": [metrics.get("tp", 0), metrics.get("fp", 0)],
            "Predicted Legit": [metrics.get("fn", 0), metrics.get("tn", 0)],
        }
        cm_df = pd.DataFrame(cm_data).set_index("")
        st.markdown("**Confusion Matrix**")
        st.table(cm_df)
    else:
        st.info(
            f"Metrics appear after >{ROLLING_WINDOW} ground-truth labels are revealed. "
            "Keep the server running to accumulate data."
        )


# ── Tab 4: Drift Monitor ───────────────────────────────────────────────────────
with tab4:
    st.subheader("🔍 Model & Feature Drift Monitor")

    if not scores or len(scores) < 100:
        st.info(f"Need ≥100 scored transactions for drift analysis. Currently: {len(scores)}.")
    else:
        from monitoring.drift_detection import PSI_MODERATE, detect_drift, psi_score

        arr  = np.array(scores)
        mid  = len(arr) // 2
        ref  = arr[mid:]   # older = reference
        cur  = arr[:mid]   # newer = current

        psi = psi_score(ref, cur)
        drift_flag, summary = detect_drift(ref.tolist(), cur.tolist())

        if drift_flag:
            st.markdown(
                f'<div class="drift-alert">⚠️ <strong>DRIFT DETECTED</strong> — '
                f'Score PSI = {psi:.4f} (threshold: {PSI_MODERATE})<br>'
                f'Reasons: {"; ".join(summary["reason"])}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="drift-ok">✅ <strong>No significant drift detected</strong> — '
                f'Score PSI = {psi:.4f} (threshold: {PSI_MODERATE})</div>',
                unsafe_allow_html=True,
            )

        # Score timeline
        chunk  = 50
        buckets = [arr[max(0, i-chunk):i].mean() for i in range(chunk, len(arr)+1, chunk)]
        bucket_df = pd.DataFrame({
            "Bucket": list(range(1, len(buckets)+1)),
            "Mean Fraud Score": buckets,
        })
        fig_drift = px.line(
            bucket_df, x="Bucket", y="Mean Fraud Score",
            title=f"Mean Fraud Score per {chunk}-Transaction Window",
            color_discrete_sequence=["#a78bfa"],
        )
        if len(buckets) > 0:
            fig_drift.add_hline(
                y=bucket_df["Mean Fraud Score"].iloc[0],
                line_dash="dot", line_color="#f59e0b",
                annotation_text="Baseline",
            )
        fig_drift.update_layout(
            plot_bgcolor="rgba(20,30,55,0.8)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0", family="Inter"),
        )
        st.plotly_chart(fig_drift, use_container_width=True)

        st.markdown(f"**PSI = `{psi:.4f}`** — PSI < 0.10 stable | 0.10–0.20 moderate | > 0.20 significant drift")


# ─── Auto-refresh ──────────────────────────────────────────────────────────────
if auto_refresh:
    time.sleep(REFRESH_INTERVAL)
    st.rerun()
