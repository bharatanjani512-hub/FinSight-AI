"""
pages/2_Batch_Detection.py

Score a whole CSV with the ML model (fast, no LLM calls).
Pick one suspicious row to send to the Transaction Analysis page for an AI investigation.
"""

import pandas as pd
import plotly.express as px
import streamlit as st

from config import settings
from src import ui

ui.setup_page("Batch Detection", "📂")
st.title("📂 Batch Fraud Detection")
st.caption("The ML model scores every row. The AI agents are NOT run per row (too slow and costly) — "
           "pick a suspicious row below to investigate it individually.")

if not ui.model_ready():
    st.stop()

from src import ml  # noqa: E402

with st.expander("Required CSV columns"):
    st.write(", ".join(ml.REQUIRED_INPUT_COLUMNS))
    st.download_button("Download sample CSV (300 test-set rows)", settings.SAMPLE_BATCH_CSV.read_bytes(),
                       "sample_batch.csv")

uploaded = st.file_uploader("Upload a transactions CSV", type="csv")
if st.button("…or use the built-in sample file"):
    st.session_state["batch_source"] = "sample"
if uploaded is not None:
    st.session_state["batch_source"] = "upload"

source = st.session_state.get("batch_source")
if not source:
    st.stop()

# ---------------------------------------------------------------- read + validate
try:
    df = pd.read_csv(uploaded if source == "upload" and uploaded is not None else settings.SAMPLE_BATCH_CSV)
except Exception as exc:
    st.error(f"Could not read the CSV file: {exc}")
    st.stop()

if df.empty:
    st.error("The CSV file has no rows.")
    st.stop()
missing = ml.validate_batch_columns(df)
if missing:
    st.error("The CSV is missing required columns: " + ", ".join(missing))
    st.stop()
if len(df) > 50_000:
    st.warning("Only the first 50,000 rows are scored.")
    df = df.head(50_000)

# ---------------------------------------------------------------- predict
try:
    results = ml.predict_batch(df)
except Exception as exc:
    st.error(f"Prediction failed — check the column values. Details: {exc}")
    st.stop()

if st.session_state.get("batch_logged") != (source, len(df)):
    ui.add_to_history(results.to_dict("records"), "Batch")
    st.session_state["batch_logged"] = (source, len(df))

flagged = (results["prediction"] == "Potentially fraudulent").sum()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows scored", len(results))
c2.metric("High risk", int((results.risk_band == "High").sum()))
c3.metric("Medium risk", int((results.risk_band == "Medium").sum()))
c4.metric("Flagged (Medium + High)", f"{flagged} ({flagged / len(results):.1%})")

left, right = st.columns(2)
counts = results["risk_band"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0).reset_index()
counts.columns = ["Risk band", "Rows"]
left.plotly_chart(px.bar(counts, x="Risk band", y="Rows", color="Risk band", title="Risk distribution",
                         color_discrete_map=ui.RISK_COLORS))
right.plotly_chart(px.histogram(results, x="fraud_score", nbins=30, title="Model score distribution",
                                color="risk_band", color_discrete_map=ui.RISK_COLORS))

if "is_fraud" in results.columns:
    hit = results.groupby("risk_band")["is_fraud"].mean().reindex(["High", "Medium", "Low"])
    st.caption("This file includes true labels. Actual fraud rate per band: " +
               ", ".join(f"{b} {r:.1%}" for b, r in hit.dropna().items()))

# ---------------------------------------------------------------- filter + download
bands = st.multiselect("Show risk bands", ["High", "Medium", "Low"], default=["High", "Medium"])
view = results[results.risk_band.isin(bands)].sort_values("fraud_score", ascending=False)
st.dataframe(view, hide_index=False)
st.download_button("⬇️ Download all results (CSV)", results.to_csv(index=False), "finsight_batch_results.csv")

# ---------------------------------------------------------------- hand one row to the AI investigation
st.markdown("### 🤖 Investigate one transaction with the AI agents")
if not view.empty:
    row_id = st.selectbox("Choose a row (index)", view.index.tolist(),
                          format_func=lambda i: f"Row {i} · score {results.loc[i, 'fraud_score']:.3f} · "
                                                f"{results.loc[i, 'risk_band']} · ₹{results.loc[i, 'amount']}")
    if st.button("Open in Transaction Analysis", type="primary"):
        st.session_state.prefill = results.loc[row_id].to_dict()
        st.session_state.form_id = st.session_state.get("form_id", 0) + 1
        st.session_state.pop("last_result", None)
        st.switch_page("pages/1_Transaction_Analysis.py")
