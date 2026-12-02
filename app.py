"""
app.py  —  Home Dashboard of FinSight AI.

Run with:   streamlit run app.py
"""

import pandas as pd
import plotly.express as px
import streamlit as st

from config import settings
from src import ui

ui.setup_page("Home Dashboard")

st.title("🛡️ FinSight AI")
st.subheader("Intelligent Fraud Detection. Explainable Decisions. Multi-Agent Investigation.")
st.info(ui.DISCLAIMER, icon="ℹ️")

if not ui.model_ready():
    st.stop()

from src import ml  # noqa: E402  (imported after the model check)

meta = ml.load_metadata()

# ---------------------------------------------------------------- session stats
st.markdown("## 📊 This Session")
history = pd.DataFrame(st.session_state["history"])
if history.empty:
    st.caption("No transactions analysed yet. Use **Transaction Analysis** or **Batch Detection** in the sidebar.")
else:
    flagged = (history["prediction"] == "Potentially fraudulent").sum()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions analysed", len(history))
    c2.metric("Potentially fraudulent", int(flagged))
    c3.metric("Likely legitimate", int(len(history) - flagged))
    c4.metric("Flagged %", f"{flagged / len(history):.1%}")

    left, right = st.columns(2)
    counts = history["risk_band"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0).reset_index()
    counts.columns = ["Risk band", "Count"]
    left.plotly_chart(px.pie(counts, names="Risk band", values="Count", hole=0.45, title="Risk distribution",
                             color="Risk band", color_discrete_map=ui.RISK_COLORS))
    right.markdown("**Recent analyses**")
    right.dataframe(history[["time", "source", "amount", "payment_app", "fraud_score", "risk_band"]].tail(10)
                    .iloc[::-1], hide_index=True)

# ---------------------------------------------------------------- model performance
st.markdown("## 🤖 Model Performance (held-out test set)")
st.caption(f"{meta['model']} · trained on {meta['train_rows']:,} rows · tested on {meta['test_rows']:,} rows "
           f"({meta['test_fraud_rate']:.2%} fraud)")

flag = meta["flagged_medium_or_high_metrics"]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Precision", flag["precision"])
c2.metric("Recall", flag["recall"])
c3.metric("F1-score", flag["f1"])
c4.metric("ROC-AUC", flag["roc_auc"])
c5.metric("PR-AUC", flag["pr_auc"], help=f"A random model scores about {meta['test_fraud_rate']:.3f}")
st.caption("Precision/recall/F1 above treat Medium + High risk as 'flagged'. "
           f"Accuracy at that setting is {flag['accuracy']}, but accuracy alone is misleading on imbalanced data.")

left, right = st.columns(2)
with left:
    st.markdown("**Risk bands (rank-based)**")
    bands = pd.DataFrame(meta["risk_band_table"]).T.reset_index()
    bands.columns = ["Band", "Test transactions", "Actual fraud rate"]
    bands["Rule"] = ["Top 5% of scores", "Next 15%", "Remaining 80%"]
    st.dataframe(bands, hide_index=True)
    st.caption("Bands are review priorities, not fraud probabilities. "
               f"Thresholds: High ≥ {meta['risk_thresholds']['high']}, Medium ≥ {meta['risk_thresholds']['medium']}.")
with right:
    cm = flag["confusion_matrix"]
    st.markdown("**Confusion matrix (Medium + High = flagged)**")
    st.dataframe(pd.DataFrame({"Predicted legit": [cm["tn"], cm["fn"]], "Predicted fraud": [cm["fp"], cm["tp"]]},
                              index=["Actual legit", "Actual fraud"]))

st.markdown("**Class imbalance handling comparison** (Random Forest, default 0.5 threshold)")
comp = pd.DataFrame(meta["imbalance_comparison_threshold_0_5"]).T[["precision", "recall", "f1", "roc_auc", "pr_auc"]]
comp.index = ["No handling", "class_weight='balanced' (used by app)", "SMOTE (training data only)"]
st.dataframe(comp)
st.caption("At the default 0.5 threshold the models flag almost nothing, which is why imbalance-aware "
           "thresholds and PR-AUC matter. This is a single illustrative comparison, not a research result.")

# ---------------------------------------------------------------- dataset
st.markdown("## 🗂️ Dataset Overview")
df = pd.read_csv(settings.TRANSACTIONS_CSV, usecols=["is_fraud", "payment_app", "hour_of_day"])
left, right = st.columns(2)
dist = df["is_fraud"].map({0: "Legitimate", 1: "Fraud"}).value_counts().reset_index()
dist.columns = ["Class", "Transactions"]
left.plotly_chart(px.bar(dist, x="Class", y="Transactions", title="Class imbalance (20,000 synthetic transactions)",
                         color="Class", color_discrete_map={"Legitimate": "#27AE60", "Fraud": "#C0392B"}),
                  )
by_hour = df.groupby("hour_of_day")["is_fraud"].mean().reset_index()
right.plotly_chart(px.line(by_hour, x="hour_of_day", y="is_fraud", markers=True, title="Fraud rate by hour of day",
                           labels={"is_fraud": "Fraud rate", "hour_of_day": "Hour"}))
