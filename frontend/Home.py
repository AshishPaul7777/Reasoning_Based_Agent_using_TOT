import streamlit as st

st.set_page_config(
    page_title="Project Aegis",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🛡️ Project Aegis — Intelligence System")
st.markdown(
    """
    AI-powered chatbot analytics platform built on **Gemini** + **FastAPI** + **Streamlit**.
    """
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    ### 📈 Forecasting
    Prophet-based traffic forecasting with LLM interpretation.
    Business-hours seasonality, cross-validation metrics, risk scoring.
    """)

with col2:
    st.markdown("""
    ### 🚨 Anomaly Detection
    Isolation Forest (numerical) + LLM Z-Score (semantic).
    Real-time alerts with severity levels and recommended actions.
    """)

with col3:
    st.markdown("""
    ### 👥 Churn Prediction
    Hybrid pipeline: LLM behavioral profiling + Random Forest.
    User risk tiers with personalised retention interventions.
    """)

with col4:
    st.markdown("""
    ### 🤖 Business Advisor
    Tree-of-Thought planning + ReAct agent loop.
    Multi-step reasoning over live data with full trace visibility.
    """)

st.divider()
st.markdown(
    "**API Base URL** — configure in the sidebar. Default: `http://localhost:8080`"
)

if "api_base" not in st.session_state:
    st.session_state.api_base = "http://localhost:8080"

with st.sidebar:
    st.header("⚙️ Settings")
    st.session_state.api_base = st.text_input(
        "FastAPI Base URL", value=st.session_state.api_base
    )
    st.caption("Make sure the FastAPI server is running before using any page.")
    st.divider()
    st.markdown("**Navigation**")
    st.markdown("Use the pages in the left sidebar to access each module.")
