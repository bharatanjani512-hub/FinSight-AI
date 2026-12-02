"""
tests/test_core.py  —  basic unit tests.   Run:  pytest -q

They test the parts that do not need the internet or an API key:
model prediction, input validation, risk categorisation and the LangGraph workflow.
"""

import math

import pandas as pd
import pytest

from config import settings
from src import ml, workflow


@pytest.fixture
def example_txn():
    """One real row from the held-out sample file."""
    return pd.read_csv(settings.SAMPLE_BATCH_CSV).iloc[0].to_dict()


def test_model_prediction_returns_valid_score(example_txn):
    result = ml.predict_transaction(example_txn)
    assert 0.0 <= result["score"] <= 1.0
    assert result["risk_band"] in {"Low", "Medium", "High"}
    assert result["prediction"] in {"Potentially fraudulent", "Likely legitimate"}


def test_valid_input_has_no_errors(example_txn):
    assert ml.validate_transaction(example_txn) == []


def test_invalid_inputs_are_caught(example_txn):
    bad = {**example_txn, "hour_of_day": 30, "payment_app": "UnknownApp"}
    bad.pop("amount")
    errors = ml.validate_transaction(bad)
    assert any("hour_of_day" in e for e in errors)
    assert any("payment_app" in e for e in errors)
    assert any("amount" in e for e in errors)


def test_optional_fields_may_be_missing(example_txn):
    txn = {**example_txn, "transaction_velocity": math.nan}
    assert ml.validate_transaction(txn) == []
    assert 0.0 <= ml.predict_transaction(txn)["score"] <= 1.0


def test_risk_categorisation_uses_saved_thresholds():
    t = ml.load_metadata()["risk_thresholds"]
    assert ml.risk_band(t["high"]) == "High"
    assert ml.risk_band((t["high"] + t["medium"]) / 2) == "Medium"
    assert ml.risk_band(0.0) == "Low"


def test_batch_prediction_adds_columns():
    df = pd.read_csv(settings.SAMPLE_BATCH_CSV).head(20)
    out = ml.predict_batch(df)
    assert {"fraud_score", "risk_band", "prediction"} <= set(out.columns)
    assert len(out) == 20


def test_missing_batch_columns_detected():
    assert "amount" in ml.validate_batch_columns(pd.DataFrame({"hour_of_day": [1]}))


def test_shap_returns_top_features(example_txn):
    items = ml.explain_transaction(example_txn)
    assert len(items) > 0
    assert {"feature", "shap_value", "direction"} <= set(items[0])


def test_workflow_without_ai(example_txn):
    state = workflow.run_investigation(example_txn, investigate=False)
    assert state["steps"] == ["validate_input", "ml_prediction", "shap_explanation", "basic_report"]
    assert state["final_report"]


def test_workflow_stops_on_invalid_input(example_txn):
    state = workflow.run_investigation({**example_txn, "hour_of_day": 99})
    assert state["steps"] == ["validate_input"]
    assert state["validation_errors"]


def test_workflow_falls_back_when_ai_fails(example_txn, monkeypatch):
    """If an AI step crashes, LangGraph must route to the ML-only report."""
    from src import llm

    monkeypatch.setattr(settings, "llm_is_configured", lambda: True)
    monkeypatch.setattr(llm, "retrieve", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("API down")))
    state = workflow.run_investigation(example_txn, investigate=True)
    assert "retrieve_knowledge (failed)" in state["steps"]
    assert state["steps"][-1] == "basic_report"
    assert "API down" in state["ai_error"]
