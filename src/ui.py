"""
src/ui.py  —  small helpers shared by the Streamlit pages.
"""

from datetime import datetime

import streamlit as st

from config import settings

RISK_COLORS = {"High": "#C0392B", "Medium": "#E67E22", "Low": "#27AE60"}

DISCLAIMER = ("Demonstration system trained on **synthetic** UPI data. Scores and AI findings are "
              "decision-support information only, not a final determination of fraud.")


def setup_page(title: str, icon: str = "🛡️"):
    """Common page setup + session state used for dashboard statistics."""
    st.set_page_config(page_title=f"FinSight AI | {title}", page_icon=icon, layout="wide")
    st.session_state.setdefault("history", [])
    with st.sidebar:
        st.markdown("### 🛡️ FinSight AI")
        st.caption("Intelligent Fraud Detection. Explainable Decisions. Multi-Agent Investigation.")
        if settings.llm_is_configured():
            st.success("Gemini API key found", icon="✅")
        else:
            st.warning("No Gemini API key: ML features work, AI features are off.", icon="⚠️")


def model_ready() -> bool:
    """Show a friendly error if the model has not been trained yet."""
    if settings.MODEL_PATH.exists() and settings.MODEL_METADATA_PATH.exists():
        return True
    st.error("The trained model was not found. In the VS Code terminal run:  `python -m models.train_model`")
    return False


def add_to_history(records: list, source: str):
    """Remember analysed transactions for the Home dashboard (this session only)."""
    now = datetime.now().strftime("%H:%M:%S")
    for r in records:
        st.session_state["history"].append({"time": now, "source": source, **r})


def risk_badge(band: str) -> str:
    return f"<span style='background:{RISK_COLORS[band]};color:white;padding:4px 12px;border-radius:12px;font-weight:600'>{band} Risk</span>"
