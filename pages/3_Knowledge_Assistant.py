"""
pages/3_Knowledge_Assistant.py

Fraud Knowledge Assistant: LangChain RAG over the documents in data/knowledge_base,
stored in ChromaDB and answered by Gemini.
"""

import streamlit as st

from config import settings
from src import ui

ui.setup_page("Knowledge Assistant", "💬")
st.title("💬 Fraud Knowledge Assistant")
st.caption("Answers come only from FinSight AI's knowledge documents (RAG). If the answer is not in them, "
           "the assistant says so.")

if not settings.llm_is_configured():
    st.warning("Add your GEMINI_API_KEY to the .env file (or Streamlit secrets) to use the assistant.")
    st.stop()

EXAMPLES = [
    "What are common digital payment fraud patterns?",
    "Why is class imbalance a problem in fraud detection?",
    "What is the difference between precision and recall?",
    "How does SMOTE work?",
    "What does SHAP explain?",
    "How can digital payment fraud be prevented?",
]

st.session_state.setdefault("chat", [])

cols = st.columns(3)
clicked = None
for i, q in enumerate(EXAMPLES):
    if cols[i % 3].button(q):
        clicked = q

for msg in st.session_state["chat"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption("📄 Sources: " + ", ".join(msg["sources"]))

question = st.chat_input("Ask a question about fraud detection...") or clicked
if question:
    st.session_state["chat"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the knowledge base..."):
            try:
                from src import llm
                result = llm.answer_question(question)
                st.markdown(result["answer"])
                st.caption("📄 Sources: " + ", ".join(result["sources"]))
                st.session_state["chat"].append({"role": "assistant", "content": result["answer"],
                                                 "sources": result["sources"]})
            except Exception as exc:
                st.error(f"The assistant could not answer (check your API key, model name or internet). Details: {exc}")

if st.session_state["chat"] and st.button("Clear chat"):
    st.session_state["chat"] = []
    st.rerun()
