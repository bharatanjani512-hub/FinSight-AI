"""
src/workflow.py  —  LangGraph part of FinSight AI

LangGraph controls the order of the investigation steps using a shared state.

    START
      -> validate_input ----(invalid)--------------------------------> END
      -> ml_prediction            (Random Forest score + risk band)
      -> shap_explanation         (SHAP top features)
      ----(no AI investigation requested / no API key)--> basic_report -> END
      -> retrieve_knowledge       (LangChain RAG from ChromaDB)
      -> agent_investigation      (CrewAI: Fraud Detection + Transaction Analyst agents)
      -> risk_assessment          (CrewAI: Risk Assessment agent)
      -> report_generation        (CrewAI: Report Generation agent)
      -> END
    If any AI step fails, the graph routes to basic_report so the user
    still gets the ML + SHAP results.
"""

from typing import Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from config import settings
from src import ml


class FraudState(TypedDict, total=False):
    """Shared state that every node reads from and writes to."""
    transaction: dict
    investigate: bool              # did the user ask for the AI investigation?
    validation_errors: list
    prediction: str
    score: float
    risk_band: str
    shap_explanation: list
    knowledge_context: str
    knowledge_sources: list
    fraud_detection_findings: str
    transaction_analysis_findings: str
    risk_assessment: str
    final_report: str
    ai_error: Optional[str]
    steps: list                    # which nodes ran (shown in the UI)


def case_summary(state: FraudState) -> str:
    """Text description of the case that is handed to the agents."""
    txn = state["transaction"]
    details = "\n".join(f"- {ml.FEATURE_LABELS.get(k, k)}: {v}" for k, v in txn.items() if k in ml.FEATURES)
    return (
        f"TRANSACTION DETAILS:\n{details}\n\n"
        f"ML MODEL (Random Forest) RESULT: {state['prediction']}, score {state['score']:.3f}, "
        f"risk band {state['risk_band']} (rank-based band; score is not a calibrated probability)\n\n"
        f"SHAP EXPLANATION (model's top features):\n{ml.shap_summary_text(state.get('shap_explanation', []))}"
    )


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def validate_input(state: FraudState) -> dict:
    return {"validation_errors": ml.validate_transaction(state["transaction"]), "steps": ["validate_input"]}


def ml_prediction(state: FraudState) -> dict:
    result = ml.predict_transaction(state["transaction"])
    return {"prediction": result["prediction"], "score": result["score"], "risk_band": result["risk_band"],
            "steps": state["steps"] + ["ml_prediction"]}


def shap_explanation(state: FraudState) -> dict:
    return {"shap_explanation": ml.explain_transaction(state["transaction"]),
            "steps": state["steps"] + ["shap_explanation"]}


def retrieve_knowledge(state: FraudState) -> dict:
    from src import llm
    try:
        query = "fraud patterns: " + ", ".join(i["label"] for i in state.get("shap_explanation", [])[:4])
        docs = llm.retrieve(query, k=3)
        return {"knowledge_context": llm.format_context(docs),
                "knowledge_sources": sorted({d.metadata.get("source") for d in docs}),
                "steps": state["steps"] + ["retrieve_knowledge"]}
    except Exception as exc:
        return {"ai_error": f"Knowledge retrieval failed: {exc}", "steps": state["steps"] + ["retrieve_knowledge (failed)"]}


def agent_investigation(state: FraudState) -> dict:
    from src import agents
    try:
        detection, analysis = agents.run_detection_and_analysis(case_summary(state), state.get("knowledge_context", ""))
        return {"fraud_detection_findings": detection, "transaction_analysis_findings": analysis,
                "steps": state["steps"] + ["agent_investigation"]}
    except Exception as exc:
        return {"ai_error": f"CrewAI investigation failed: {exc}", "steps": state["steps"] + ["agent_investigation (failed)"]}


def risk_assessment(state: FraudState) -> dict:
    from src import agents
    try:
        risk = agents.run_risk_assessment(case_summary(state), state["fraud_detection_findings"],
                                          state["transaction_analysis_findings"])
        return {"risk_assessment": risk, "steps": state["steps"] + ["risk_assessment"]}
    except Exception as exc:
        return {"ai_error": f"Risk assessment failed: {exc}", "steps": state["steps"] + ["risk_assessment (failed)"]}


def report_generation(state: FraudState) -> dict:
    from src import agents
    try:
        report = agents.run_report_writer(case_summary(state), state["fraud_detection_findings"],
                                          state["transaction_analysis_findings"], state["risk_assessment"])
        return {"final_report": report, "steps": state["steps"] + ["report_generation"]}
    except Exception as exc:
        return {"ai_error": f"Report generation failed: {exc}", "steps": state["steps"] + ["report_generation (failed)"]}


def basic_report(state: FraudState) -> dict:
    """ML + SHAP only report (used when AI is skipped or fails)."""
    note = ("AI investigation was not requested." if not state.get("investigate")
            else "AI investigation unavailable: " + (state.get("ai_error") or "Gemini API key not configured."))
    text = (f"{note}\n\nThe ML model rated this transaction '{state['risk_band']}' risk "
            f"(score {state['score']:.3f}). Main model factors:\n{ml.shap_summary_text(state.get('shap_explanation', []))}")
    return {"final_report": text, "steps": state["steps"] + ["basic_report"]}


# ---------------------------------------------------------------------------
# Routing functions (conditional edges)
# ---------------------------------------------------------------------------

def after_validation(state: FraudState) -> str:
    return "invalid" if state["validation_errors"] else "valid"


def after_shap(state: FraudState) -> str:
    return "investigate" if state.get("investigate") and settings.llm_is_configured() else "skip"


def after_ai_step(state: FraudState) -> str:
    return "failed" if state.get("ai_error") else "ok"


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------

def build_graph():
    g = StateGraph(FraudState)
    for name, fn in [("validate_input", validate_input), ("ml_prediction", ml_prediction),
                     ("shap_explanation", shap_explanation), ("retrieve_knowledge", retrieve_knowledge),
                     ("agent_investigation", agent_investigation), ("risk_assessment", risk_assessment),
                     ("report_generation", report_generation), ("basic_report", basic_report)]:
        g.add_node(name, fn)

    g.add_edge(START, "validate_input")
    g.add_conditional_edges("validate_input", after_validation, {"invalid": END, "valid": "ml_prediction"})
    g.add_edge("ml_prediction", "shap_explanation")
    g.add_conditional_edges("shap_explanation", after_shap,
                            {"investigate": "retrieve_knowledge", "skip": "basic_report"})
    g.add_conditional_edges("retrieve_knowledge", after_ai_step, {"ok": "agent_investigation", "failed": "basic_report"})
    g.add_conditional_edges("agent_investigation", after_ai_step, {"ok": "risk_assessment", "failed": "basic_report"})
    g.add_conditional_edges("risk_assessment", after_ai_step, {"ok": "report_generation", "failed": "basic_report"})
    g.add_conditional_edges("report_generation", after_ai_step, {"ok": END, "failed": "basic_report"})
    g.add_edge("basic_report", END)
    return g.compile()


_GRAPH = None


def run_investigation(transaction: dict, investigate: bool = False) -> FraudState:
    """Entry point used by the Streamlit pages."""
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()
    return _GRAPH.invoke({"transaction": transaction, "investigate": investigate, "steps": []})
