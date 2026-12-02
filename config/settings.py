"""
config/settings.py

Central configuration for FinSight AI.

Every other module imports paths, model settings and API keys from here,
so nothing is hardcoded anywhere else in the project.

Secrets are read in this order:
1. Streamlit secrets (used on Streamlit Community Cloud)
2. Environment variables / the local .env file (used in VS Code)
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

# BASE_DIR is the FinSight-AI folder (one level above this config folder)
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
KNOWLEDGE_BASE_DIR = DATA_DIR / "knowledge_base"
CHROMA_DIR = DATA_DIR / "chroma_db"

MODELS_DIR = BASE_DIR / "models"

# Raw dataset files (the student's synthetic UPI research dataset)
TRANSACTIONS_CSV = RAW_DATA_DIR / "transactions.csv"
USERS_CSV = RAW_DATA_DIR / "users.csv"
MERCHANTS_CSV = RAW_DATA_DIR / "merchants.csv"
DATA_DICTIONARY_CSV = RAW_DATA_DIR / "data_dictionary.csv"

# Small sample file for the Batch Detection page (created by train_model.py)
SAMPLE_BATCH_CSV = DATA_DIR / "sample_batch.csv"

# Saved model artefacts (created by models/train_model.py)
MODEL_PATH = MODELS_DIR / "fraud_model.pkl"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

# Load the local .env file if it exists (it does not exist on Streamlit Cloud)
load_dotenv(BASE_DIR / ".env")


# ---------------------------------------------------------------------------
# Secret / setting lookup
# ---------------------------------------------------------------------------

def get_setting(name: str, default: str = "") -> str:
    """Return a setting from Streamlit secrets, then environment variables."""
    # 1. Streamlit secrets – only available when running inside Streamlit
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        # No secrets.toml file, or not running under Streamlit – that's fine
        pass

    # 2. Environment variable (filled from .env by load_dotenv above)
    return os.getenv(name, default)


# ---------------------------------------------------------------------------
# LLM settings (Gemini)
# ---------------------------------------------------------------------------

GEMINI_API_KEY = get_setting("GEMINI_API_KEY")
GEMINI_MODEL = get_setting("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_EMBEDDING_MODEL = get_setting("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

# The placeholder value copied from .env.example does not count as a real key
_PLACEHOLDERS = {"", "your-gemini-api-key-here"}


def llm_is_configured() -> bool:
    """True only when a real Gemini API key has been set."""
    return GEMINI_API_KEY not in _PLACEHOLDERS


# ---------------------------------------------------------------------------
# Machine learning settings
# ---------------------------------------------------------------------------

TARGET_COLUMN = "is_fraud"
RANDOM_STATE = 42  # same seed as the research train/test split
TEST_SIZE = 0.20   # 80% train / 20% test, stratified on is_fraud

# Risk bands are rank-based (see the decisions log): the share of transactions,
# ranked by model score, that falls into each band on the held-out test set.
# These are review-priority bands, NOT calibrated fraud probabilities.
HIGH_RISK_TOP_SHARE = 0.05    # top 5% of scores  -> High Risk
MEDIUM_RISK_NEXT_SHARE = 0.15  # next 15% of scores -> Medium Risk


# ---------------------------------------------------------------------------
# Quick self-check: run `python -m config.settings` from the project folder
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Project folder:      ", BASE_DIR)
    for label, path in [
        ("transactions.csv", TRANSACTIONS_CSV),
        ("users.csv", USERS_CSV),
        ("merchants.csv", MERCHANTS_CSV),
        ("data_dictionary.csv", DATA_DICTIONARY_CSV),
    ]:
        status = "found" if path.exists() else "MISSING"
        print(f"{label:21s}{status}")
    print("Gemini configured:   ", llm_is_configured(), "(False until you add your API key to .env)")
