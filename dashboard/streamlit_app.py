"""
dashboard/streamlit_app.py
---------------------------
Real-time fraud detection dashboard with four sections:
  1. Live Feed        — Auto-refresh table of recent transactions
  2. Flagged Alerts   — Fraud flags with SHAP waterfall charts
  3. Rolling Metrics  — Precision / Recall / F1 over time
  4. Drift Monitor    — Score distribution + KS-test drift indicator
"""

import json
import os
import time
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# ─── Config ───────────────────────────────────────────────────────────────────
SCORING_URL = os.getenv("SCORING_SERVICE_URL", "http://scoring_service:8000")
REFRESH_INTERVAL = int(os.getenv("REFRESH_INTERVAL_SECONDS", 3))
ROLLING_WINDOW = int(os.getenv("ROLLING_WINDOW", 200))

st.set_page_config(
    page_title="Fraud Detection Monitor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Styling ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0f1117; color: #e0e0e0; }

    /* Cards */
    .metric-card {
        background: #1e2130;
        border-radius: 12px;
        padding: 20px 24px;
        border: 1px solid #2d3148;
        margin-bottom: 12px;
    }

    /* Fraud badge */
    .fraud-badge {
        background: #ff4b4b22;
        border: 1px solid #ff4b4b;
        color: #ff4b4b;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.8em;
        font-weight: 600;
    }
    .legit-badge {
        background: #00c87822;
        border: 1px solid #00c878;
        color: #00c878;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.8em;
        font-weight: 600;
    }

    /* Header */
    h1 { color: #a78bfa; }
    h2, h3 { color: #c4b5fd; }

    /* Sidebar */
    .css-1d391kg { background-color: #161823; }

    /* Expander */
    .streamlit-expanderHeader {
        background-color: #1e2130;
        border-radius: 8px;
    }

    /* Alert box */
    .drift-alert {
        background: #ff4b4b22;
        border: 2px solid #ff4b4b;
        border-radius: 10px;
        padding: 16px;
        margin: 12px 0;
    }
    .drift-ok {
        background: #00c87822;
        border: 2px solid #00c878;
        border-radius: 10px;
        padding: 16px;
        margin: 12px 0;
    }
</style>
""", unsafe_allow_html=True)


# ─── Data fetchers ────────────────────────────────────────────────────────────
@st.cache_data(ttl=REFRESH_INTERVAL)
def fetch_recent(limit: int = 100) -> pd.DataFrame:
    try:
        r = requests.get(f"{SCORING_URL}/recent?limit={limit}", timeout=5)
        r.raise_for_status()
        data = r.json()
        if not data:
            return pd.DataFrame()
        df = pd.DataFrame(data)
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
        df["timestamp"] = df["timestamp"].dt.tz_convert("Asia/Kolkata")
        return df
    except Exception as e:
        st.warning(f"Could not fetch recent transactions: {e}")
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
def fetch_score_history() -> list[float]:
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


# ─── SHAP chart ───────────────────────────────────────────────────────────────
def shap_waterfall_chart(shap_info: dict) -> go.Figure:
    top = shap_info.get("top_features", [])
    if not top:
        return None
    features = [f["feature"] for f in top]
    values = [f["shap_value"] for f in top]
    colors = ["#ff4b4b" if v > 0 else "#00c878" for v in values]

    fig = go.Figure(go.Bar(
        x=values,
        y=features,
        orientation="h",
        marker_color=colors,
        text=[f"{v:+.4f}" for v in values],
        textposition="outside",
    ))
    fig.update_layout(
        title="SHAP Feature Contributions (→ pushes toward fraud)",
        xaxis_title="SHAP Value",
        yaxis=dict(autorange="reversed"),
        plot_bgcolor="#1e2130",
        paper_bgcolor="#1e2130",
        font=dict(color="#e0e0e0"),
        height=300,
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🛡️ Fraud Detection")
    st.markdown("---")
    healthy = check_health()
    if healthy:
        st.success("✅ Scoring service online")
    else:
        st.error("❌ Scoring service offline")

    st.markdown("**Configuration**")
    st.caption(f"Rolling window: **{ROLLING_WINDOW}** transactions")
    st.caption(f"Refresh: every **{REFRESH_INTERVAL}s**")
    st.caption(f"Scoring URL: `{SCORING_URL}`")

    st.markdown("---")
    auto_refresh = st.checkbox("Auto-refresh", value=True)
    if st.button("🔄 Refresh now"):
        st.cache_data.clear()
        st.rerun()


# ─── Header ───────────────────────────────────────────────────────────────────
st.title("🛡️ Real-Time Fraud Detection Dashboard")
st.caption(f"Last updated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")

# Fetch data
df = fetch_recent(200)
metrics = fetch_metrics()
score_history = fetch_score_history()

# ─── KPI row ──────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)

total = len(df)
flagged = int(df["is_fraud_pred"].sum()) if not df.empty and "is_fraud_pred" in df.columns else 0
flag_rate = (flagged / total * 100) if total > 0 else 0

k1.metric("Transactions (last 200)", f"{total:,}")
k2.metric("Fraud Flags", f"{flagged}", delta=f"{flag_rate:.2f}% rate")
k3.metric("Precision", f"{metrics.get('precision', 0):.2%}" if metrics else "—")
k4.metric("Recall", f"{metrics.get('recall', 0):.2%}" if metrics else "—")
k5.metric("F1 Score", f"{metrics.get('f1', 0):.2%}" if metrics else "—")

st.markdown("---")

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(
    ["📋 Live Feed", "🚨 Flagged Alerts", "📈 Rolling Metrics", "🔍 Drift Monitor"]
)


# ── Tab 1: Live Feed ──────────────────────────────────────────────────────────
with tab1:
    st.subheader("Recent Transactions")
    if df.empty:
        st.info("Waiting for transactions to stream in…")
    else:
        display_df = df[["tx_id", "timestamp", "amount", "fraud_score", "is_fraud_pred", "ground_truth"]].copy()
        display_df = display_df.rename(columns={
            "tx_id": "Transaction ID",
            "timestamp": "Time",
            "amount": "Amount (€)",
            "fraud_score": "Fraud Score",
            "is_fraud_pred": "Flagged",
            "ground_truth": "Ground Truth",
        })
        display_df["Flagged"] = display_df["Flagged"].map({True: "🚨 Fraud", False: "✅ Legit"})
        display_df["Ground Truth"] = display_df["Ground Truth"].map(
            {True: "🚨 Fraud", False: "✅ Legit", None: "⏳ Pending"}
        )
        display_df["Amount (€)"] = display_df["Amount (€)"].apply(lambda x: f"€{x:,.2f}" if x else "—")
        display_df["Fraud Score"] = display_df["Fraud Score"].apply(lambda x: f"{x:.4f}")
        display_df["Time"] = display_df["Time"].dt.strftime("%H:%M:%S")

        st.dataframe(
            display_df.head(50),
            use_container_width=True,
            hide_index=True,
        )

        # Mini bar chart of scores
        fig_scores = px.histogram(
            df, x="fraud_score", nbins=40,
            title="Distribution of Fraud Scores (recent 200 transactions)",
            color_discrete_sequence=["#a78bfa"],
        )
        fig_scores.update_layout(
            plot_bgcolor="#1e2130", paper_bgcolor="#1e2130",
            font=dict(color="#e0e0e0"),
            xaxis_title="Fraud Score", yaxis_title="Count",
        )
        st.plotly_chart(fig_scores, use_container_width=True)


# ── Tab 2: Flagged Alerts ─────────────────────────────────────────────────────
with tab2:
    st.subheader("🚨 Fraud Alerts")
    if df.empty:
        st.info("No data yet.")
    else:
        fraud_df = df[df["is_fraud_pred"] == True].copy()
        if fraud_df.empty:
            st.success("No fraud flagged in the recent window.")
        else:
            st.markdown(f"**{len(fraud_df)} fraud transaction(s) flagged** in the last 200 scored:")
            for _, row in fraud_df.head(20).iterrows():
                ts_str = row["timestamp"].strftime("%H:%M:%S") if hasattr(row["timestamp"], "strftime") else str(row["timestamp"])
                with st.expander(
                    f"🚨 `{row['tx_id'][:16]}…` | Score: {row['fraud_score']:.4f} | "
                    f"€{row.get('amount', 0):,.2f} | {ts_str}"
                ):
                    col_a, col_b = st.columns([2, 1])
                    with col_a:
                        shap_raw = row.get("shap_values")
                        if shap_raw:
                            if isinstance(shap_raw, str):
                                shap_info = json.loads(shap_raw)
                            else:
                                shap_info = shap_raw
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
                            st.caption("SHAP values not available for this transaction.")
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


# ── Tab 3: Rolling Metrics ────────────────────────────────────────────────────
with tab3:
    st.subheader("📈 Rolling Precision / Recall / F1")
    st.caption(
        f"Computed over the last **{ROLLING_WINDOW}** transactions where ground truth is known. "
        "Ground truth is revealed with a simulated ~100-transaction chargeback delay."
    )

    if metrics and metrics.get("count", 0) > 0:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Precision", f"{metrics['precision']:.2%}")
        c2.metric("Recall", f"{metrics['recall']:.2%}")
        c3.metric("F1", f"{metrics['f1']:.2%}")
        c4.metric("Evaluated Txns", f"{metrics['count']:,}")

        # Confusion matrix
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
            "Metrics will appear once ground truth has been backfilled for "
            f"at least {ROLLING_WINDOW} transactions. "
            "This happens after a ~100-transaction chargeback delay."
        )


# ── Tab 4: Drift Monitor ──────────────────────────────────────────────────────
with tab4:
    st.subheader("🔍 Model & Feature Drift Monitor")

    if not score_history or len(score_history) < 100:
        st.info("Drift detection needs at least 100 scored transactions. Streaming in…")
    else:
        from monitoring.drift_detection import PSI_MODERATE, detect_drift, psi_score
        import numpy as np

        scores = np.array(score_history)
        mid = len(scores) // 2
        ref_scores = scores[mid:]    # older half = reference
        cur_scores = scores[:mid]    # newer half = current

        psi = psi_score(ref_scores, cur_scores)
        drift_flag, summary = detect_drift(ref_scores.tolist(), cur_scores.tolist())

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

        # Score timeline chart
        chunk = 100
        buckets = [scores[max(0, i-chunk):i].mean()
                   for i in range(chunk, len(scores)+1, chunk)]
        bucket_df = pd.DataFrame({
            "Bucket": list(range(1, len(buckets)+1)),
            "Mean Fraud Score": buckets,
        })
        fig_drift = px.line(
            bucket_df, x="Bucket", y="Mean Fraud Score",
            title=f"Mean Fraud Score per {chunk}-Transaction Window",
            color_discrete_sequence=["#a78bfa"],
        )
        fig_drift.add_hline(
            y=bucket_df["Mean Fraud Score"].iloc[0] if len(buckets) > 0 else 0,
            line_dash="dot", line_color="#f59e0b",
            annotation_text="Baseline",
        )
        fig_drift.update_layout(
            plot_bgcolor="#1e2130", paper_bgcolor="#1e2130",
            font=dict(color="#e0e0e0"),
        )
        st.plotly_chart(fig_drift, use_container_width=True)

        st.markdown(f"**PSI Score:** `{psi:.4f}`")
        st.markdown(
            "PSI < 0.10 → stable | 0.10–0.20 → moderate change | > 0.20 → significant drift"
        )
        if summary.get("ks_drifted_features"):
            st.markdown(
                f"**KS-drifted features:** `{'`, `'.join(summary['ks_drifted_features'][:10])}`"
            )


# ─── Auto-refresh ─────────────────────────────────────────────────────────────
if auto_refresh:
    time.sleep(REFRESH_INTERVAL)
    st.rerun()
