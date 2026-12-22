# Disease Prediction from Medical Data

## 1. Objective
Predict the likelihood of heart disease, diabetes and breast cancer from patient data.

## 2. Datasets
| Dataset | Patients | Features | Source |
|---|---|---|---|
| Heart disease | 303 | 13 (age, chest pain, cholesterol etc.) | UCI Cleveland; these results used a GitHub copy (kb22/Heart-Disease-Prediction) |
| Diabetes | 768 | 8 (glucose, BMI, age etc.) | Pima Indians, GitHub copy (jbrownlee/Datasets) |
| Breast cancer | 569 | 30 cell measurements | UCI Wisconsin Diagnostic, via scikit-learn |

## 3. Method
- Stratified 80/20 train/test split.
- Median or mode imputation, scaling and one-hot encoding inside a pipeline.
- Logistic Regression, SVM, Random Forest and XGBoost, tuned by grid search with 5-fold cross-validation (ROC-AUC).
- Best model per disease chosen by cross-validation score.
- Flagging threshold (0.10 to 0.60) chosen by F2 score on out-of-fold training predictions, which favours recall.

## 4. Results
Selected models at the default 0.5 threshold:

| Disease | Model | CV AUC | Test AUC | Recall |
|---|---|---|---|---|
| Heart | Random Forest | 0.919 | 0.885 | 71% |
| Diabetes | SVM | 0.846 | 0.805 | 50% |
| Breast cancer | Logistic Regression | 0.996 | 0.996 | 93% |

With the tuned threshold:

| Disease | Threshold | Recall | Precision | Missed | False alarms |
|---|---|---|---|---|---|
| Heart | 0.22 | 100% | 64% | 0 of 28 | 16 |
| Diabetes | 0.15 | 94% | 51% | 3 of 54 | 50 |
| Breast cancer | 0.18 | 98% | 91% | 1 of 42 | 4 |

All four algorithms are compared in results.csv and roc_curves.png.

## 5. Discussion
Lowering the threshold catches far more patients at the cost of more false alarms. This suits screening, where a flag leads to further testing. For diabetes, about half of flagged patients do not have it.

## 6. Limitations
- Small datasets, so scores are uncertain. Zero missed heart cases on 61 test patients will not necessarily repeat.
- Threshold tuning was added after seeing test recall at 0.5, so the final figures may be somewhat optimistic.
- Populations are narrow (the diabetes data covers only Pima women).
- Probabilities are not clinically validated or specifically calibrated.

## 7. Future work
External validation, probability calibration and feature-importance explanations.
