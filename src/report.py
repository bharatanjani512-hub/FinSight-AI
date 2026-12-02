"""
src/report.py  —  builds the downloadable investigation report (TXT and PDF).
"""

import uuid
from datetime import datetime

from fpdf import FPDF

DISCLAIMER = ("DISCLAIMER: This report is decision-support information produced by a demonstration "
              "system trained on synthetic data. AI-generated findings may contain errors. It is NOT a "
              "final determination of fraud or criminal activity; human review is required.")


def build_report_text(state: dict) -> str:
    from src import ml

    report_id = "FS-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4].upper()
    txn = "\n".join(f"  {ml.FEATURE_LABELS.get(k, k)}: {v}" for k, v in state["transaction"].items()
                    if k in ml.FEATURES)

    def section(title, body):
        return f"\n{title}\n{'-' * len(title)}\n{body or 'Not available (AI investigation not run or failed).'}\n"

    return (
        f"FINSIGHT AI - FRAUD INVESTIGATION REPORT\nReport ID: {report_id}\n"
        f"Generated: {datetime.now():%Y-%m-%d %H:%M}\n"
        + section("1. Transaction Details", txn)
        + section("2. Machine Learning Result",
                  f"  Prediction: {state['prediction']}\n  Model score: {state['score']:.3f}\n"
                  f"  Risk category: {state['risk_band']} (rank-based review-priority band)")
        + section("3. Important SHAP Features (model explanation)", ml.shap_summary_text(state.get("shap_explanation", [])))
        + section("4. Fraud Detection Agent Findings (AI-generated)", state.get("fraud_detection_findings"))
        + section("5. Transaction Analyst Findings (AI-generated)", state.get("transaction_analysis_findings"))
        + section("6. Risk Assessment Agent Findings (AI-generated)", state.get("risk_assessment"))
        + section("7. Investigation Summary and Next Steps", state.get("final_report"))
        + f"\n{DISCLAIMER}\n"
    )


def _latin1(text: str) -> str:
    """PDF core fonts only support Latin-1, so replace other characters."""
    replacements = {"₹": "Rs.", "–": "-", "—": "-", "‘": "'", "’": "'", "“": '"', "”": '"', "•": "-", "…": "..."}
    for a, b in replacements.items():
        text = text.replace(a, b)
    return text.encode("latin-1", "replace").decode("latin-1")


def build_report_pdf(report_text: str) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    for line in _latin1(report_text).replace("**", "").split("\n"):
        pdf.multi_cell(0, 5, line, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
