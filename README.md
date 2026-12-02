# 🛡️ FinSight AI – Multi-Agent Financial Fraud Investigation System

*Intelligent Fraud Detection. Explainable Decisions. Multi-Agent Investigation.*

An MSc Data Science practical. A Random Forest fraud model + SHAP explanations + a LangGraph workflow
that runs CrewAI specialist agents, with LangChain RAG (ChromaDB) for fraud knowledge. Built with Streamlit.

> ⚠️ Trained on a **synthetic** UPI dataset. Results are illustrative and are **not** suitable for real
> banking decisions. AI findings are decision support, not a determination of fraud.

## Project structure
```
FinSight-AI/
├── app.py                     Home dashboard (session stats, model performance, dataset overview)
├── pages/
│   ├── 1_Transaction_Analysis.py   one transaction: ML + SHAP + optional AI agents + report download
│   ├── 2_Batch_Detection.py        score a CSV, filter, download, send a row to the AI investigation
│   ├── 3_Knowledge_Assistant.py    RAG chatbot over data/knowledge_base
│   └── 4_About.py                  architecture and limitations
├── src/
│   ├── ml.py          features, validation, prediction, risk bands, SHAP        (scikit-learn, SHAP)
│   ├── llm.py         Gemini connection, prompt template, RAG with ChromaDB    (LangChain)
│   ├── agents.py      four specialist agents                                     (CrewAI)
│   ├── workflow.py    state graph that runs the investigation                    (LangGraph)
│   ├── report.py      TXT / PDF report
│   └── ui.py          shared Streamlit helpers
├── models/train_model.py   trains + evaluates the model → fraud_model.pkl, model_metadata.json
├── config/settings.py      paths, settings, API key loading
├── data/raw/               transactions.csv, users.csv, merchants.csv, data_dictionary.csv
├── data/knowledge_base/    5 markdown documents used for RAG
├── data/sample_batch.csv   300 held-out test rows for the batch demo
└── tests/test_core.py      unit tests (pytest)
```

## Run locally (macOS, VS Code)
Open the `FinSight-AI` folder in VS Code → **Terminal → New Terminal**:
```bash
source .venv/bin/activate          # prompt must start with (.venv)
pip install -r requirements.txt    # only needed once
cp .env.example .env               # then open .env and paste your Gemini API key
streamlit run app.py
```
The browser opens at http://localhost:8501. Stop the app with **Ctrl + C** in the terminal.

- The trained model is already included. To retrain: `python -m models.train_model` (≈15 s).
- Run the tests: `pytest -q`
- Without an API key the ML, SHAP, batch and report features still work; the AI features are switched off.

## Gemini API key (free tier)
1. Go to https://aistudio.google.com/apikey and sign in with a Google account.
2. Click **Create API key**, then copy it.
3. In `.env`, set `GEMINI_API_KEY=<your key>`.
4. If you see a "model not found" error, copy a current Flash model ID from AI Studio into `GEMINI_MODEL`.

## Deploy to Streamlit Community Cloud
1. Create an empty GitHub repository (e.g. `FinSight-AI`).
2. In the VS Code terminal:
   ```bash
   git init
   git add .
   git commit -m "FinSight AI"
   git branch -M main
   git remote add origin https://github.com/<your-username>/FinSight-AI.git
   git push -u origin main
   ```
   `.gitignore` keeps `.env`, `.venv` and caches out of GitHub. The model (≈7 MB) and data (≈4 MB) are uploaded.
3. Go to https://share.streamlit.io → **Create app** → pick the repository, branch `main`, main file `app.py`.
4. **Advanced settings** → Python version **3.13** → in **Secrets** paste:
   ```toml
   GEMINI_API_KEY = "your-key-here"
   GEMINI_MODEL = "gemini-2.5-flash"
   ```
5. Click **Deploy**. The first build takes a few minutes.

## Dataset
Synthetic UPI transactions (20,000 rows, 2,000 users, 400 merchants, ≈3.8% fraud) from the student's
research work. Source: *add the GitHub URL / citation here*. Notes:
- ~44% of `time_since_last_txn_min` values are negative (generation artefact); the absolute value is used,
  as in the research preprocessing.
- `is_high_risk_user` is a data-generation flag and is not used as a feature.

## Method summary
- Stratified 80/20 split, `random_state=42` (same as the research notebooks).
- Pipeline: median imputation + one-hot encoding + `RandomForestClassifier(class_weight="balanced")`.
- Compared with no imbalance handling and with SMOTE (training data only, inside the pipeline).
- Metrics: precision, recall, F1, confusion matrix, ROC-AUC, PR-AUC.
- Risk bands are rank-based: top 5% test scores = High, next 15% = Medium, rest = Low.
