"""
pages/1_Transaction_Analysis.py

Analyse ONE transaction:
  ML prediction -> SHAP explanation -> (optional) CrewAI multi-agent investigation
All steps are orchestrated by the LangGraph workflow in src/workflow.py.
"""

import math

import pandas as pd
import plotly.express as px
import streamlit as st

from config import settings
from src import ui

ui.setup_page("Transaction Analysis", "🔍")
st.title("🔍 Transaction Analysis & AI Investigation")
st.caption(ui.DISCLAIMER)

if not ui.model_ready():
    st.stop()

from src import ml, report, workflow  # noqa: E402

meta = ml.load_metadata()
options = meta["category_options"]

# Defaults used for a blank form (training medians / common values)
BLANK = {**meta["numeric_medians"], "transaction_type": "P2M", "payment_app": "GPay", "device_type": "Android",
         "user_kyc_status": "Verified", "user_city_tier": "Tier 1", "receiver_type": "Merchant"}

st.session_state.setdefault("prefill", BLANK)
st.session_state.setdefault("form_id", 0)

# ---------------------------------------------------------------- example loaders
sample = ml.predict_batch(pd.read_csv(settings.SAMPLE_BATCH_CSV))  # scored once for the "high-risk" button
st.markdown("**Fill the form quickly with a real test-set transaction (never used in training):**")
b1, b2, b4, b3 = st.columns(4)
if b1.button("🟢 Random legitimate example"):
    st.session_state.prefill = sample[sample.is_fraud == 0].sample(1).iloc[0].to_dict()
    st.session_state.form_id += 1
if b2.button("🔴 Random fraud example"):
    st.session_state.prefill = sample[sample.is_fraud == 1].sample(1).iloc[0].to_dict()
    st.session_state.form_id += 1
if b4.button("🟠 Random high-risk example"):
    st.session_state.prefill = sample[sample.risk_band == "High"].sample(1).iloc[0].to_dict()
    st.session_state.form_id += 1
if b3.button("⚪ Reset to blank"):
    st.session_state.prefill = BLANK
    st.session_state.form_id += 1

p, fid = st.session_state.prefill, st.session_state.form_id
if "is_fraud" in p:
    st.caption(f"Loaded example {p.get('transaction_id', '')} — dataset label: "
               f"**{'Fraud' if p['is_fraud'] == 1 else 'Legitimate'}** (the model does not see this label).")


def num(key, default=0.0):
    value = p.get(key, default)
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return abs(float(value))  # dataset has some negative "minutes since last txn" values


def pick(key):
    return options[key].index(p[key]) if p.get(key) in options[key] else 0


# ---------------------------------------------------------------- the form
with st.form(f"txn_form_{fid}"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("##### 💳 Transaction")
        amount = st.number_input("Amount (₹)", 1.0, 1_000_000.0, num("amount", 500.0), step=50.0)
        hour = st.slider("Hour of day (0-23)", 0, 23, int(num("hour_of_day", 14)))
        weekend = st.checkbox("Weekend", bool(num("is_weekend")))
        txn_type = st.selectbox("Transaction type", options["transaction_type"], pick("transaction_type"))
        app = st.selectbox("Payment app", options["payment_app"], pick("payment_app"))
        receiver = st.selectbox("Receiver type", options["receiver_type"], pick("receiver_type"))
        recurring = st.checkbox("Recurring payment", bool(num("recurring_payment_flag")))
    with c2:
        st.markdown("##### 👤 User profile")
        kyc = st.selectbox("KYC status", options["user_kyc_status"], pick("user_kyc_status"))
        tier = st.selectbox("City tier", options["user_city_tier"], pick("user_city_tier"))
        device = st.selectbox("Device type", options["device_type"], pick("device_type"))
        avg_monthly = st.number_input("Usual transactions per month", 0.0, 1000.0, num("user_avg_monthly_txn", 30))
        avg_value = st.number_input("Usual transaction value (₹)", 0.0, 1_000_000.0, num("user_avg_txn_value", 800))
        loyalty = st.slider("Loyalty score (0-1)", 0.0, 1.0, num("user_loyalty_score", 0.5))
    with c3:
        st.markdown("##### 🚩 Behaviour signals")
        new_device = st.checkbox("New / unrecognised device", bool(num("new_device_flag")))
        ip_mismatch = st.checkbox("IP location mismatch", bool(num("ip_location_mismatch")))
        failed = st.slider("Failed PIN attempts (24h)", 0, 5, int(num("failed_attempts_last_24h")))
        velocity = st.number_input("Rapid successive transactions (0-4, blank = unknown)", 0.0, 4.0,
                                   num("transaction_velocity"), step=1.0)
        deviation = st.number_input("Amount deviation score (0-20, blank = unknown)", 0.0, 20.0,
                                    num("amount_deviation_score"))
        minutes = st.number_input("Minutes since last transaction (blank = first txn)", 0.0, 1_000_000.0,
                                  num("time_since_last_txn_min"))

    st.divider()
    investigate = st.checkbox("🤖 Run AI multi-agent investigation (CrewAI + Gemini, about 4 API calls)",
                              value=False, disabled=not settings.llm_is_configured(),
                              help="Add GEMINI_API_KEY to .env to enable." if not settings.llm_is_configured() else None)
    submitted = st.form_submit_button("Analyse transaction", type="primary")

# ---------------------------------------------------------------- run the LangGraph workflow
if submitted:
    txn = {
        "amount": amount, "hour_of_day": hour, "is_weekend": int(weekend), "transaction_type": txn_type,
        "payment_app": app, "receiver_type": receiver, "recurring_payment_flag": int(recurring),
        "user_kyc_status": kyc, "user_city_tier": tier, "device_type": device,
        "user_avg_monthly_txn": avg_monthly, "user_avg_txn_value": avg_value, "user_loyalty_score": loyalty,
        "new_device_flag": int(new_device), "ip_location_mismatch": int(ip_mismatch),
        "failed_attempts_last_24h": failed,
        "transaction_velocity": float("nan") if velocity is None else velocity,
        "amount_deviation_score": float("nan") if deviation is None else deviation,
        "time_since_last_txn_min": float("nan") if minutes is None else minutes,
    }
    with st.spinner("Running LangGraph workflow" + (" with CrewAI agents (this can take ~30-60 s)..." if investigate else "...")):
        try:
            state = workflow.run_investigation(txn, investigate=investigate)
        except Exception as exc:
            st.error(f"Workflow failed: {exc}")
            st.stop()
    st.session_state["last_result"] = state
    if not state.get("validation_errors"):
        ui.add_to_history([{**txn, "fraud_score": state["score"], "risk_band": state["risk_band"],
                            "prediction": state["prediction"]}], "Single")

# ---------------------------------------------------------------- show results
state = st.session_state.get("last_result")
if state:
    st.divider()
    if state.get("validation_errors"):
        st.error("Invalid input:\n\n" + "\n".join(f"- {e}" for e in state["validation_errors"]))
        st.stop()

    st.markdown("## Result")
    c1, c2, c3 = st.columns([2, 1, 1])
    c1.markdown(f"### {state['prediction']} &nbsp; {ui.risk_badge(state['risk_band'])}", unsafe_allow_html=True)
    c2.metric("Model score", f"{state['score']:.3f}", help="Random Forest output. Not a calibrated probability.")
    band_rate = meta["risk_band_table"][state["risk_band"]]["actual_fraud_rate"]
    c3.metric(f"Fraud rate in {state['risk_band']} band (test set)", f"{band_rate:.1%}")
    st.caption("LangGraph path: " + " → ".join(state.get("steps", [])))

    st.markdown("### 📈 Model explanation (SHAP — computed from the model, not an LLM)")
    shap_items = state.get("shap_explanation", [])
    if shap_items:
        chart = pd.DataFrame(shap_items)
        chart["Effect"] = chart["shap_value"].apply(lambda v: "Increases risk" if v > 0 else "Decreases risk")
        fig = px.bar(chart.iloc[::-1], x="shap_value", y="label", orientation="h", color="Effect",
                     color_discrete_map={"Increases risk": "#C0392B", "Decreases risk": "#27AE60"},
                     labels={"shap_value": "SHAP value (impact on fraud score)", "label": ""})
        st.plotly_chart(fig)
        st.text(ml.shap_summary_text(shap_items))
    else:
        st.warning("SHAP explanation is not available for this prediction.")

    if state.get("fraud_detection_findings"):
        st.markdown("### 🤖 AI multi-agent investigation (LLM-generated — may contain errors)")
        if state.get("knowledge_sources"):
            st.caption("Knowledge retrieved with RAG: " + ", ".join(state["knowledge_sources"]))
        with st.expander("🕵️ Fraud Detection Agent", expanded=True):
            st.markdown(state["fraud_detection_findings"])
        with st.expander("📊 Transaction Analyst Agent", expanded=True):
            st.markdown(state["transaction_analysis_findings"])
        if state.get("risk_assessment"):
            with st.expander("⚖️ Risk Assessment Agent", expanded=True):
                st.markdown(state["risk_assessment"])

    if state.get("ai_error"):
        st.warning(f"AI investigation stopped early — showing ML results only. Details: {state['ai_error']}")

    st.markdown("### 📝 Investigation summary")
    st.markdown(state.get("final_report", ""))

    text = report.build_report_text(state)
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download report (TXT)", text, "finsight_report.txt")
    d2.download_button("⬇️ Download report (PDF)", report.build_report_pdf(text), "finsight_report.pdf",
                       mime="application/pdf")
