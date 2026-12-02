# Class Imbalance in Fraud Detection

## What is class imbalance?
In fraud datasets, fraudulent transactions are a small minority. In the FinSight AI dataset only about 3.8% of transactions are labelled as fraud; in many real-world payment datasets the share is far smaller. This is called class imbalance.

## Why is it a problem?
Most learning algorithms try to minimise overall error. When one class dominates, a model can achieve very high accuracy by predicting "legitimate" for everything. For example, with 3.8% fraud, a model that never predicts fraud is about 96% accurate but catches zero fraud. Accuracy alone is therefore misleading.

## Better evaluation metrics
- **Precision**: of the transactions flagged as fraud, how many really were fraud. Low precision means many false alarms.
- **Recall (sensitivity)**: of all real fraud cases, how many the model caught. Low recall means fraud slips through.
- **F1-score**: the harmonic mean of precision and recall, a single balance of the two.
- **Confusion matrix**: counts of true positives, false positives, true negatives and false negatives.
- **ROC-AUC**: how well the model ranks fraud above legitimate transactions across all thresholds. It can look optimistic on highly imbalanced data.
- **PR-AUC (average precision)**: the area under the precision-recall curve. It focuses on the minority class and is usually more informative for fraud. A random model's PR-AUC equals the fraud rate.

## Precision vs recall trade-off
Lowering the decision threshold catches more fraud (higher recall) but raises more false alarms (lower precision). Banks choose a threshold based on the cost of missed fraud versus the cost of reviewing false alarms and inconveniencing customers.

## Techniques for handling imbalance
- **Class weighting** (for example `class_weight="balanced"` in scikit-learn): mistakes on the rare class are penalised more heavily during training. Simple, and it does not create new data.
- **Random undersampling**: removes some majority-class rows. Fast, but throws information away.
- **Random oversampling**: duplicates minority-class rows. Risk of overfitting to those exact rows.
- **SMOTE (Synthetic Minority Over-sampling Technique)**: creates new synthetic minority examples by interpolating between a minority example and one of its nearest minority-class neighbours.

## Avoiding data leakage
Resampling such as SMOTE must be applied only to the training data, after the train/test split (or inside each cross-validation fold). If synthetic samples are created before splitting, information from the test set leaks into training and the evaluation becomes over-optimistic.

## Imbalance handling and explanations
Different imbalance techniques can change not only performance but also which features a model relies on. This means feature explanations (such as SHAP values) can differ between models trained with different techniques, which is why explanation consistency is a research question in its own right.
