"""
pages/4_About.py  —  explains the project, architecture and limitations.
"""

import streamlit as st

from src import ui

ui.setup_page("About the Project", "📘")
st.title("📘 About FinSight AI")

st.markdown("""
**FinSight AI** is an MSc Data Science practical that combines a machine learning fraud model with
explainable AI and a team of AI agents to support the investigation of suspicious UPI transactions.

It is *inspired by* my research on **class imbalance handling and SHAP explanation consistency in Indian
digital payment fraud detection**. It is an application-level demonstration: it does **not** reproduce
or prove the research findings.
""")

st.markdown("### How the three AI frameworks work together")
st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#F2F5F9", fontname="Helvetica"];
  input [label="Transaction input"]; validate [label="validate_input"];
  ml [label="ml_prediction\\n(Random Forest)"]; shap [label="shap_explanation\\n(SHAP)"];
  rag [label="retrieve_knowledge\\n(LangChain RAG + ChromaDB)", fillcolor="#DCEBFA"];
  crew1 [label="agent_investigation\\n(CrewAI: Detection + Analyst)", fillcolor="#FBE5D6"];
  crew2 [label="risk_assessment\\n(CrewAI: Risk agent)", fillcolor="#FBE5D6"];
  crew3 [label="report_generation\\n(CrewAI: Report agent)", fillcolor="#FBE5D6"];
  basic [label="basic_report\\n(ML + SHAP only)"]; out [label="Report", shape=oval];
  input -> validate -> ml -> shap -> rag -> crew1 -> crew2 -> crew3 -> out;
  shap -> basic [label="AI not requested", style=dashed]; rag -> basic [label="error", style=dashed];
  crew1 -> basic [style=dashed]; crew2 -> basic [style=dashed]; crew3 -> basic [style=dashed]; basic -> out;
}
""")

c1, c2, c3 = st.columns(3)
c1.markdown("#### 🔗 LangChain\nConnects to Gemini, holds the prompt templates, and runs **RAG**: "
            "documents → chunks → embeddings → ChromaDB → retrieval → grounded answer.")
c2.markdown("#### 🕸️ LangGraph\nThe **workflow controller**. A state graph decides the order of the steps, "
            "skips the AI when it isn't requested, and falls back to ML-only results if an AI step fails.")
c3.markdown("#### 👥 CrewAI\nFour **specialist agents** (Fraud Detection, Transaction Analyst, Risk Assessment, "
            "Report Writer), each with a role, goal, backstory and task. They receive real ML and SHAP results.")

st.markdown("### Dataset and model")
st.markdown("""
- **Data:** synthetic UPI dataset, 20,000 transactions, about 3.8% fraud (labels generated from weighted behavioural signals plus randomness).
- **Model:** Random Forest with `class_weight="balanced"` in a scikit-learn pipeline; stratified 80/20 split (`random_state=42`).
- **Evaluation:** precision, recall, F1, confusion matrix, ROC-AUC and PR-AUC — not accuracy alone.
- **Explainability:** SHAP TreeExplainer shows which features pushed each score up or down.
- **Risk bands:** rank-based (top 5% High, next 15% Medium) — review priorities, not probabilities.
""")

st.markdown("### Limitations")
st.markdown("""
- The data is synthetic, so the results are illustrative and do not reflect real bank performance.
- The fraud signal in the data is weak, so the model ranks risk better than chance but makes many false alarms.
- Agent outputs are LLM-generated and can be wrong; they are decision support only.
- No SHAP-consistency comparison across models is performed in this app.
- Not suitable for real banking decisions.
""")
