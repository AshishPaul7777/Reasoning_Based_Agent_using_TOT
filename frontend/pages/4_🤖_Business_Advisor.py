import streamlit as st
import requests
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import get_api_base

st.set_page_config(page_title="Business Advisor", page_icon="🤖", layout="wide")
st.title("🤖 Intelligent Business Advisor")
st.caption("Tree-of-Thought planning + ReAct agent loop — powered by Gemini")

api_base = get_api_base()

EXAMPLE_QUERIES = [
    "Why is our chatbot satisfaction score declining and what should we do?",
    "We have a spike in support tickets this week. What's likely causing it?",
    "Which users are most at risk of churning this month?",
    "Should we scale up our chatbot infrastructure for the upcoming holiday season?",
    "How can we reduce our average response time from 4s to under 2s?",
]

with st.sidebar:
    st.header("Advisor Settings")
    use_tot = st.toggle("Use Tree-of-Thought planning", value=True)
    st.divider()
    st.markdown("**Example queries:**")
    for q in EXAMPLE_QUERIES:
        if st.button(q[:50] + "…", use_container_width=True, key=q):
            st.session_state["advisor_query"] = q

query = st.text_area(
    "Ask the Advisor",
    value=st.session_state.get("advisor_query", ""),
    height=100,
    placeholder="E.g. Why is our chatbot satisfaction score declining and what should we do?",
)
context = st.text_input("Additional context (optional)", placeholder="E.g. Q4 traffic is 3× normal")

ask = st.button("Ask Advisor", type="primary")

if ask and query.strip():
    with st.spinner("Reasoning… (Tree-of-Thought + ReAct — this may take 30–90s)"):
        try:
            resp = requests.post(
                f"{api_base}/api/v1/advisor/ask",
                json={
                    "query": query,
                    "context": context,
                    "use_tree_of_thought": use_tot,
                },
                timeout=300,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            st.error(f"API error: {e}")
            st.stop()

    # Final answer
    st.subheader("💡 Final Answer")
    st.success(data["final_answer"])

    c1, c2 = st.columns(2)
    c1.metric("Confidence", f"{data['confidence']:.0%}")
    c2.metric("Reasoning Mode", "ToT + ReAct" if use_tot else "ReAct only")

    # Recommended actions
    if data.get("recommended_actions"):
        st.subheader("✅ Recommended Actions")
        for i, action in enumerate(data["recommended_actions"], 1):
            st.markdown(f"**{i}.** {action}")

    # Tree-of-Thought branches
    if data.get("thought_branches"):
        st.subheader("🌳 Tree-of-Thought Branches")
        cols = st.columns(len(data["thought_branches"]))
        for col, branch in zip(cols, data["thought_branches"]):
            selected = branch["selected"]
            with col:
                if selected:
                    st.success(f"**Branch {branch['branch_id']}** ✓ Selected\n\nScore: `{branch['score']:.2f}`")
                else:
                    st.info(f"**Branch {branch['branch_id']}**\n\nScore: `{branch['score']:.2f}`")
                with st.expander("View reasoning"):
                    st.write(branch["reasoning"])

    # ReAct trace
    if data.get("react_trace"):
        st.subheader("🔄 ReAct Agent Trace")
        for step in data["react_trace"]:
            with st.expander(f"Step {step['step']} — {step.get('action') or 'Final Reasoning'}"):
                if step.get("thought"):
                    st.markdown(f"**Thought:** {step['thought']}")
                if step.get("action"):
                    st.markdown(f"**Action:** `{step['action']}`")
                if step.get("action_input"):
                    st.code(step["action_input"], language="text")
                if step.get("observation"):
                    st.markdown(f"**Observation:** {step['observation']}")
elif ask:
    st.warning("Please enter a question.")
else:
    st.info("Enter a business question above or pick an example from the sidebar.")
