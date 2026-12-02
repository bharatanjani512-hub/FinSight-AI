"""
src/agents.py  —  CrewAI part of FinSight AI

Four specialist agents. Each one receives REAL results from the app
(transaction details, ML score, SHAP values, retrieved knowledge) and is told
not to invent data.

The LangGraph workflow (src/workflow.py) calls these three functions in order:
  1. run_detection_and_analysis()  -> Fraud Detection Agent + Transaction Analyst Agent
  2. run_risk_assessment()         -> Risk Assessment Agent
  3. run_report_writer()           -> Report Generation Agent
"""

import os

# Turn off CrewAI's anonymous telemetry (keeps the demo quiet and offline-friendly)
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from crewai import LLM, Agent, Crew, Process, Task  # noqa: E402

from config import settings  # noqa: E402

RULES = (
    "Use ONLY the facts given to you. Do not invent transaction data, scores, "
    "statistics or regulations. If evidence is weak or conflicting, say so. "
    "This is decision support, not a final determination of fraud."
)


def get_crew_llm():
    """Gemini model for CrewAI (CrewAI's native Gemini integration)."""
    if not settings.llm_is_configured():
        raise RuntimeError("Gemini API key is missing. Add GEMINI_API_KEY to your .env file.")
    return LLM(model=f"gemini/{settings.GEMINI_MODEL}", api_key=settings.GEMINI_API_KEY, temperature=0.2)


def make_agents(llm) -> dict:
    """Create the four specialist agents (role, goal, backstory)."""
    common = {"llm": llm, "allow_delegation": False, "verbose": False}
    return {
        "detector": Agent(
            role="Fraud Detection Specialist",
            goal="Analyse the ML prediction and transaction details to identify suspicious indicators.",
            backstory="You review alerts produced by a fraud-scoring model at a digital payments company. "
                      "You are careful to separate what the model says from what is proven. " + RULES,
            **common),
        "analyst": Agent(
            role="Financial Transaction Analyst",
            goal="Investigate the transaction's behaviour patterns and compare them with known fraud patterns.",
            backstory="You are an analyst who knows common UPI fraud patterns and compares each case "
                      "against the supplied fraud knowledge. " + RULES,
            **common),
        "risk": Agent(
            role="Financial Risk Analyst",
            goal="Weigh supporting and conflicting evidence and give a reasoned overall risk assessment.",
            backstory="You make balanced risk judgements and never claim certainty without evidence. " + RULES,
            **common),
        "reporter": Agent(
            role="Fraud Investigation Report Specialist",
            goal="Write a clear, structured investigation summary with sensible next steps.",
            backstory="You write concise reports for fraud operations teams. " + RULES,
            **common),
    }


def _run(agents: list, tasks: list) -> list:
    """Run a small sequential crew and return each task's text output."""
    crew = Crew(agents=agents, tasks=tasks, process=Process.sequential, verbose=False)
    crew.kickoff()
    return [t.output.raw if t.output else "" for t in tasks]


def run_detection_and_analysis(case_text: str, knowledge: str, llm=None) -> tuple:
    """Agents 1 and 2. Returns (fraud_detection_findings, transaction_analysis_findings)."""
    a = make_agents(llm or get_crew_llm())
    detect_task = Task(
        description="Review this case and list the suspicious and reassuring indicators.\n\nCASE:\n" + case_text,
        expected_output="5-8 bullet points: suspicious indicators, reassuring indicators, and a one-line initial finding.",
        agent=a["detector"],
    )
    analyse_task = Task(
        description="Compare the case with the fraud knowledge below. Which known patterns does it match or "
                    "not match? Explain the possible suspicious behaviour.\n\nCASE:\n" + case_text +
                    "\n\nFRAUD KNOWLEDGE:\n" + knowledge,
        expected_output="A short paragraph plus up to 5 bullet points naming matching / non-matching patterns.",
        agent=a["analyst"],
        context=[detect_task],
    )
    detection, analysis = _run([a["detector"], a["analyst"]], [detect_task, analyse_task])
    return detection, analysis


def run_risk_assessment(case_text: str, detection: str, analysis: str, llm=None) -> str:
    """Agent 3. Returns the risk assessment text."""
    a = make_agents(llm or get_crew_llm())
    task = Task(
        description="Give an overall risk assessment for this case.\n\nCASE:\n" + case_text +
                    "\n\nFRAUD DETECTION FINDINGS:\n" + detection + "\n\nTRANSACTION ANALYSIS:\n" + analysis,
        expected_output="Overall risk (Low/Medium/High) with 3-5 sentences of reasoning, listing supporting "
                        "evidence and conflicting evidence separately.",
        agent=a["risk"],
    )
    return _run([a["risk"]], [task])[0]


def run_report_writer(case_text: str, detection: str, analysis: str, risk: str, llm=None) -> str:
    """Agent 4. Returns the investigation summary and recommended next steps."""
    a = make_agents(llm or get_crew_llm())
    task = Task(
        description="Write the final investigation summary using everything below.\n\nCASE:\n" + case_text +
                    "\n\nFRAUD DETECTION FINDINGS:\n" + detection + "\n\nTRANSACTION ANALYSIS:\n" + analysis +
                    "\n\nRISK ASSESSMENT:\n" + risk,
        expected_output="Two sections: 'Investigation Summary' (one paragraph) and 'Recommended Next Steps' "
                        "(3-5 bullet points, e.g. contact customer, verify device, review account history).",
        agent=a["reporter"],
    )
    return _run([a["reporter"]], [task])[0]
