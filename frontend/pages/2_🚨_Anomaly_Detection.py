import streamlit as st
import requests
import json
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import get_api_base

st.set_page_config(page_title="Anomaly Detection", page_icon="🚨", layout="wide")
st.title("🚨 Multi-Layer Anomaly Detection")
st.caption("Isolation Forest (numerical) + LLM Z-Score (semantic)")

api_base = get_api_base()

SEVERITY_COLORS = {
    "CRITICAL": "🔴",
    "HIGH": "🟠",
    "MEDIUM": "🟡",
    "LOW": "🟢",
}

with st.sidebar:
    st.header("Detection Settings")
    enable_semantic = st.toggle("Enable Semantic Detection (LLM)", value=True)
    n_logs = st.slider("Number of synthetic logs", 20, 200, 80, step=20)
    run = st.button("Run Detection", type="primary", use_container_width=True)

    st.divider()
    st.markdown("**Or paste custom logs (JSON)**")
    custom_json = st.text_area("Custom conversation logs JSON", height=150)

if run:
    # Build payload
    if custom_json.strip():
        try:
            logs = json.loads(custom_json)
        except json.JSONDecodeError as e:
            st.error(f"Invalid JSON: {e}")
            st.stop()
    else:
        # Use the data generator via a tiny helper
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "backend"))
        from app.utils.data_generator import generate_conversation_logs
        logs = [l.model_dump() for l in generate_conversation_logs(n=n_logs)]

    payload = {"logs": logs, "enable_semantic": enable_semantic}

    with st.spinner("Analyzing conversations…"):
        try:
            resp = requests.post(
                f"{api_base}/api/v1/anomaly/detect",
                json=payload,
                timeout=180,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            st.error(f"API error: {e}")
            st.stop()

    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Analyzed", data["total_analyzed"])
    col2.metric("Anomalies Found", data["anomalies_found"],
                delta=f"{data['anomalies_found']/data['total_analyzed']*100:.1f}%")
    alerts = data["alerts"]
    col3.metric("Critical/High", sum(1 for a in alerts if a["severity"] in ("CRITICAL","HIGH")))
    col4.metric("Semantic", sum(1 for a in alerts if "SEMANTIC" in a["anomaly_type"]))

    # LLM summary
    st.subheader("📋 Summary")
    st.info(data["summary"])

    # Alerts table
    if alerts:
        st.subheader(f"⚠️ Alerts ({len(alerts)})")
        for a in sorted(alerts, key=lambda x: ["CRITICAL","HIGH","MEDIUM","LOW"].index(x["severity"])):
            icon = SEVERITY_COLORS.get(a["severity"], "⚪")
            with st.expander(f"{icon} [{a['severity']}] {a['conversation_id']} — {a['anomaly_type']}"):
                st.markdown(f"**Description:** {a['description']}")
                st.markdown(f"**Recommended Action:** {a['recommended_action']}")
                if a.get("zscore"):
                    st.markdown(f"**Z-Score:** `{a['zscore']:.3f}`")
                if a.get("isolation_score"):
                    st.markdown(f"**Isolation Score:** `{a['isolation_score']:.4f}`")
    else:
        st.success("No anomalies detected in the analyzed conversations.")
else:
    st.info("Configure settings in the sidebar and click **Run Detection**.")
