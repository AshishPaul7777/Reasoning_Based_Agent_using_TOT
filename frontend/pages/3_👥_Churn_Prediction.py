import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import get_api_base

st.set_page_config(page_title="Churn Prediction", page_icon="👥", layout="wide")
st.title("👥 Churn Risk Prediction")
st.caption("Hybrid: LLM behavioral profiling + Random Forest classifier")

api_base = get_api_base()

TIER_COLORS = {"CRITICAL": "#e74c3c", "HIGH": "#e67e22", "MEDIUM": "#f1c40f", "LOW": "#2ecc71"}

with st.sidebar:
    st.header("Prediction Settings")
    n_users = st.slider("Number of synthetic users", 10, 100, 30, step=10)
    run = st.button("Run Churn Prediction", type="primary", use_container_width=True)

if run:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "backend"))
    from app.utils.data_generator import generate_user_sessions
    users = [u.model_dump() for u in generate_user_sessions(n=n_users)]

    with st.spinner(f"Analyzing {n_users} users…"):
        try:
            resp = requests.post(
                f"{api_base}/api/v1/churn/predict",
                json={"users": users},
                timeout=300,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            st.error(f"API error: {e}")
            st.stop()

    predictions = data["predictions"]

    # KPI row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Analyzed", data["total_analyzed"])
    k2.metric("High/Critical Risk", data["high_risk_count"])
    avg_prob = sum(p["churn_probability"] for p in predictions) / len(predictions)
    k3.metric("Avg Churn Prob", f"{avg_prob:.1%}")
    critical = sum(1 for p in predictions if p["risk_tier"] == "CRITICAL")
    k4.metric("Critical Users", critical)

    # Executive summary
    st.subheader("📋 Executive Summary")
    st.info(data["executive_summary"])

    col_chart, col_dist = st.columns([2, 1])

    with col_chart:
        df = pd.DataFrame([
            {
                "user_id": p["user_id"],
                "churn_probability": p["churn_probability"],
                "risk_tier": p["risk_tier"],
            }
            for p in predictions
        ])
        fig = px.bar(
            df.head(20),
            x="user_id", y="churn_probability",
            color="risk_tier",
            color_discrete_map=TIER_COLORS,
            title="Top 20 Users by Churn Risk",
            labels={"churn_probability": "Churn Probability", "user_id": "User ID"},
            template="plotly_dark",
        )
        fig.update_layout(height=380, xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

    with col_dist:
        tier_counts = df["risk_tier"].value_counts().reset_index()
        fig2 = px.pie(
            tier_counts, names="risk_tier", values="count",
            color="risk_tier", color_discrete_map=TIER_COLORS,
            title="Risk Distribution", template="plotly_dark",
        )
        fig2.update_layout(height=380)
        st.plotly_chart(fig2, use_container_width=True)

    # Detailed user cards (Critical + High only)
    st.subheader("🔍 High-Risk User Details")
    high_risk = [p for p in predictions if p["risk_tier"] in ("CRITICAL", "HIGH")]
    if high_risk:
        for p in high_risk[:10]:
            tier_icon = "🔴" if p["risk_tier"] == "CRITICAL" else "🟠"
            with st.expander(f"{tier_icon} {p['user_id']} — {p['churn_probability']:.1%} churn risk"):
                st.markdown(f"**Risk Tier:** `{p['risk_tier']}`")
                st.markdown("**Top Risk Factors:**")
                for f in p["top_risk_factors"]:
                    st.markdown(f"- {f}")
                st.markdown(f"**Recommended Intervention:** {p['recommended_intervention']}")
    else:
        st.success("No high-risk users detected in this batch.")
else:
    st.info("Click **Run Churn Prediction** in the sidebar to analyze synthetic users.")
