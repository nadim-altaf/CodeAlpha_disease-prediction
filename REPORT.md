# Disease Prediction from Medical Data

## 1. Objective
Predict the likelihood of heart disease, diabetes and breast cancer from patient data.

## 2. Datasets
| Dataset | Patients | With disease | Features | Source used for these results |
|---|---|---|---|---|
| Heart disease | 303 | 138 | 13 | GitHub copy (kb22/Heart-Disease-Prediction) of UCI Cleveland, converted to UCI codes |
| Diabetes | 768 | 268 | 8 | Pima Indians, GitHub copy (jbrownlee/Datasets) |
| Breast cancer | 569 | 212 | 30 | UCI Wisconsin Diagnostic, via scikit-learn |

## 3. Method
- Median or mode imputation, scaling and one-hot encoding inside a pipeline.
- Logistic Regression, SVM (sigmoid-calibrated), Random Forest and XGBoost, tuned by grid search (ROC-AUC).
- Nested cross-validation (5 folds, repeated 3 times): the model, its settings and the flagging threshold are all chosen without the patients being scored.
- Flagging threshold (0.05 to 0.60) chosen by F2 score, which favours recall.
- Final saved models repeat the same procedure on all patients.

## 4. Results
Ranking quality (ROC-AUC, mean and standard deviation over 15 folds):

| Disease | AUC | Final model |
|---|---|---|
| Heart | 0.910 ± 0.041 | Random Forest |
| Diabetes | 0.827 ± 0.029 | Random Forest |
| Breast cancer | 0.995 ± 0.005 | Logistic Regression |

Flagging, averaged over 3 repeats (every patient scored once per repeat):

| Disease | Recall at 0.5 | Recall, tuned | Precision, tuned | Missed, tuned | False alarms, tuned |
|---|---|---|---|---|---|
| Heart | 77% | 94% | 66% | 8 of 138 | 67 of 165 healthy |
| Diabetes | 55% | 92% | 51% | 22 of 268 | 238 of 500 healthy |
| Breast cancer | 96% | 97% | 93% | 6 of 212 | 15 of 357 healthy |

The four algorithms are close, especially on heart and diabetes (differences are within
one standard deviation), so the choice of final model matters little. See results.csv.

## 5. Discussion
- Lowering the threshold finds far more patients with heart disease or diabetes, at the cost of many false alarms. About half of those flagged for diabetes do not have it.
- For breast cancer the tuned threshold changes little.
- Most used features: vessels seen on fluoroscopy, thallium test and chest pain type (heart); glucose and BMI (diabetes). Breast cancer measurements are highly correlated, so shuffling any one has little effect. These are not causes.
- Heart, by sex: recall 89% for women and 95% for men; false-alarm rate 26% and 52%. Only 24 women have the disease, so this is very uncertain.

## 6. Limitations
- Small datasets. The fold-to-fold spread does not capture how a new population would differ.
- The F2 goal and threshold range are design choices, not clinical ones.
- Narrow populations (the diabetes data covers only Pima women).
- Probabilities are not clinically validated.
- The GitHub heart copy has one duplicated row. Its category codes were converted by matching category counts, not checked row by row against UCI.

## 7. Changes from the earlier version
The earlier figures came from a single train/test split, with threshold tuning added after
seeing test results. The new figures are lower for heart recall (94%, previously 100%)
and are a fairer estimate. The earlier report's heart table also did not match the
saved results.csv and screening.csv.

## 8. Future work
External validation on another population, and per-patient explanations.
