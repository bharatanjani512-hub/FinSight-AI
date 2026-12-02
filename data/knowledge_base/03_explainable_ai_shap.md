# Explainable AI and SHAP

## Why explainability matters in fraud detection
A fraud model's decision can block a customer's payment or trigger an investigation. Analysts, customers and regulators may need to know why a transaction was flagged. Explainable AI (XAI) methods help humans understand and check model behaviour.

## What is SHAP?
SHAP (SHapley Additive exPlanations) is based on Shapley values from cooperative game theory. It treats each feature as a "player" and fairly distributes the difference between the model's prediction for one transaction and the model's average prediction among the features.

For one transaction:
- a **positive** SHAP value means the feature pushed the fraud score **up**
- a **negative** SHAP value means the feature pushed the fraud score **down**
- the size of the value shows how strong the push was
- base value + sum of all SHAP values = the model's output for that transaction

## Local vs global explanations
- **Local**: why the model scored this specific transaction the way it did.
- **Global**: which features matter most on average across many transactions (for example, the mean absolute SHAP value per feature).

## TreeExplainer
For tree-based models such as Random Forest, SHAP's TreeExplainer computes exact SHAP values efficiently using the tree structure.

## Important limitations
- SHAP explains the **model**, not the real world. A high SHAP value means the model relied on that feature, not that the feature caused fraud.
- Correlated features can share or swap credit, which can make explanations less stable.
- If the model is weak or biased, its explanations faithfully describe a weak or biased model.
- Explanations can change between models trained with different data-balancing techniques, so they should be compared carefully rather than assumed to be stable.

## In FinSight AI
FinSight AI shows SHAP values computed from the Random Forest model (the model's explanation). Any text written by the AI agents is a separate, LLM-generated interpretation of those values and is labelled as such.
