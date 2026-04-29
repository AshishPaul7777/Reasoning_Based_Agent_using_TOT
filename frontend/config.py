import streamlit as st

API_BASE_DEFAULT = "http://localhost:8080"


def get_api_base() -> str:
    if "api_base" not in st.session_state:
        st.session_state.api_base = API_BASE_DEFAULT
    with st.sidebar:
        st.session_state.api_base = st.text_input(
            "FastAPI Base URL",
            value=st.session_state.api_base,
            key="api_base_input",
        )
    return st.session_state.api_base
