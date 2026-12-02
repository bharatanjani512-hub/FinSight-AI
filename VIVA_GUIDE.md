# FinSight AI – Viva Guide (simple answers)

## 1-minute explanation
"FinSight AI helps a fraud analyst check a UPI transaction. First a Random Forest model gives a fraud score
and risk band. SHAP shows which features pushed that score up or down. If the analyst asks for it,
a LangGraph workflow runs four CrewAI agents: they read the ML result, the SHAP explanation and fraud
knowledge retrieved with LangChain RAG, and write a risk assessment and an investigation report.
There is also a chatbot that answers fraud questions from a small knowledge base. The data is synthetic,
so this is a demonstration of the architecture, not a production fraud system."

## Flow from input to output
Form or CSV → validate input → Random Forest score → risk band → SHAP top features →
(optional) RAG retrieval → Fraud Detection + Transaction Analyst agents → Risk Assessment agent →
Report agent → report on screen + TXT/PDF download.

## Key numbers to remember (held-out test set, 4,000 rows)
- Dataset: 20,000 synthetic UPI transactions, 3.8% fraud.
- ROC-AUC ≈ 0.70, PR-AUC ≈ 0.08 (random model ≈ 0.038 → roughly 2× better than random).
- High band ≈ 9.5% actual fraud, Low band ≈ 2.6% → the model ranks risk, but the signal is weak.
- At the default 0.5 threshold, the model without imbalance handling catches **zero** fraud.

## Likely viva questions

**1. What does your project do?**
It detects potentially fraudulent UPI transactions with machine learning, explains each prediction
with SHAP, and uses AI agents to write an investigation report.

**2. Why did you choose this project?**
It extends my research on class imbalance and SHAP in Indian digital payment fraud into a practical
application that shows how ML and generative AI can work together.

**3. How is it related to your research?**
It uses the same synthetic UPI dataset and train/test split, compares imbalance handling (none,
class weighting, SMOTE) and shows SHAP explanations. It does not test SHAP consistency across models;
that remains part of the research.

**4. Why is machine learning alone not enough here?**
ML gives a score and SHAP gives numbers, but an investigator also needs context, comparison with known
fraud patterns, a reasoned assessment and a written report. The agents and RAG add that layer.

**5. Why LangChain?**
It gives a standard way to connect to Gemini, write prompt templates and build RAG
(loaders, text splitters, embeddings, the Chroma vector store and retrievers).

**6. Why LangGraph?**
It controls the workflow as a state graph: nodes are steps, edges decide the order, and conditional edges
skip the AI when it isn't requested or fall back to an ML-only report if an AI step fails.

**7. Why CrewAI?**
It makes it easy to define agents with a role, goal, backstory and task, and run them as a team
where one agent's output becomes another agent's context.

**8. Difference between LangChain, LangGraph and CrewAI?**
LangChain = building blocks for LLM apps (models, prompts, RAG). LangGraph = workflow/orchestration
(which step runs next, with shared state). CrewAI = role-based multi-agent teamwork.

**9. How do the agents communicate?**
Inside a crew, task `context` passes the Fraud Detection agent's output to the Transaction Analyst.
Between crews, the LangGraph shared state carries each result to the next node.

**10. What does RAG do in your app?**
It finds the most relevant paragraphs from five fraud documents (stored as embeddings in ChromaDB) and
gives them to the LLM, so answers are grounded in those documents instead of the LLM's memory.
The sources are shown under each answer.

**11. How is SHAP used?**
TreeExplainer computes, for one transaction, how much each feature pushed the fraud score up (positive)
or down (negative). One-hot columns are added back together so each original feature has one value.

**12. Is SHAP output the same as the agents' explanation?**
No. SHAP values come from the model. The agents' text is an LLM-generated interpretation and is
labelled as AI-generated in the app.

**13. What is class imbalance and why does it matter?**
Only 3.8% of transactions are fraud. A model can ignore fraud and still be ~96% accurate. In my
comparison, the model without imbalance handling catches zero fraud at the 0.5 threshold.

**14. Why is accuracy not enough?**
Because predicting "legitimate" for everything gives high accuracy and zero fraud detection.
I report precision, recall, F1, confusion matrix, ROC-AUC and PR-AUC.

**15. Precision vs recall?**
Precision: of the flagged transactions, how many were really fraud. Recall: of all fraud, how many
we caught. Lowering the threshold raises recall but lowers precision.

**16. What is SMOTE?**
It creates synthetic minority (fraud) samples by interpolating between a fraud example and its nearest
fraud neighbours. I apply it only to training data, inside the pipeline, to avoid data leakage.

**17. Why class_weight="balanced" for the main model?**
It is simple, creates no artificial data, and makes errors on fraud cost more during training.

**18. How are the risk categories decided?**
Rank-based: the top 5% of test-set scores are High, the next 15% are Medium. Random Forest scores are not
calibrated probabilities, so I don't claim "45% chance of fraud". The app shows the real fraud rate per band.

**19. How did you avoid data leakage?**
Stratified split before any fitting; the imputer, encoder and SMOTE are fitted on training data only
(inside the pipeline); the batch sample file contains only test rows.

**20. Why is model performance modest?**
The synthetic labels mix several weak signals with randomness, so no feature separates fraud cleanly
(the best single feature has ROC-AUC ≈ 0.61). That is realistic, and it is exactly why an investigation
layer and human review are useful.

**21. What happens if the Gemini API fails?**
Each AI node catches the error, LangGraph routes to the ML-only report, and the app shows a warning.
ML, SHAP and batch scoring never depend on the API.

**22. Limitations?**
Synthetic data; weak signal; LLM outputs can be wrong; no real customer history; no SHAP-consistency
comparison; not production-ready.

**23. Future improvements?**
Real (anonymised) data, threshold tuning by business cost, gradient boosting models, SHAP consistency
comparison across imbalance techniques, analyst feedback loop, user authentication.

## Screenshot checklist for the report
Home dashboard · Transaction form with a high-risk example · SHAP chart · AI agent findings ·
PDF report · Batch results and charts · Knowledge Assistant answer with sources · About page diagram ·
`pytest` passing · deployed app URL.
