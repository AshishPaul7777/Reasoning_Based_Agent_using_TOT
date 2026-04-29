import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import get_api_base

st.set_page_config(page_title="Traffic Forecasting", page_icon="📈", layout="wide")
st.title("📈 Chatbot Traffic Forecasting")
st.caption("Prophet-based time-series forecast with LLM interpretation")

api_base = get_api_base()

with st.sidebar:
    st.header("Forecast Parameters")
    periods = st.slider("Forecast periods", min_value=1, max_value=30, value=7)
    frequency = st.selectbox("Frequency", ["D", "W", "H"], index=0,
                              format_func=lambda x: {"D": "Daily", "W": "Weekly", "H": "Hourly"}[x])
    run = st.button("Run Forecast", type="primary", use_container_width=True)

if run:
    with st.spinner("Running Prophet model…"):
        try:
            resp = requests.post(
                f"{api_base}/api/v1/forecast/",
                json={"periods": periods, "frequency": frequency},
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            st.error(f"API error: {e}")
            st.stop()

    # Metrics row
    m1, m2, m3 = st.columns(3)
    m1.metric("MAPE", f"{data['metrics']['mape']:.2f}%")
    m2.metric("RMSE", f"{data['metrics']['rmse']:.2f}")
    m3.metric("Risk Factor", data["risk_factor"],
              delta_color="inverse" if data["risk_factor"] != "LOW" else "normal")

    # Forecast chart
    forecast = data["forecast"]
    df = pd.DataFrame(forecast)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["ds"], y=df["yhat"],
        mode="lines+markers", name="Predicted",
        line=dict(color="#4f8ef7", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=df["ds"].tolist() + df["ds"].tolist()[::-1],
        y=df["yhat_upper"].tolist() + df["yhat_lower"].tolist()[::-1],
        fill="toself", fillcolor="rgba(79,142,247,0.15)",
        line=dict(color="rgba(0,0,0,0)"),
        name="95% Confidence",
    ))
    fig.update_layout(
        title=f"Traffic Forecast — Next {periods} {frequency}",
        xaxis_title="Date", yaxis_title="Volume",
        height=420, template="plotly_dark",
    )
    st.plotly_chart(fig, use_container_width=True)

    # LLM interpretation
    st.subheader("🧠 LLM Interpretation")
    st.info(data["llm_interpretation"])

    # Raw table
    with st.expander("Raw forecast data"):
        st.dataframe(df, use_container_width=True)
else:
    st.info("Configure parameters in the sidebar and click **Run Forecast**.")
