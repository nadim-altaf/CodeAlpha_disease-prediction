# Disease Prediction from Medical Data

## 1. Objective
To predict the chance of heart disease, diabetes and breast cancer from patient data.

## 2. Datasets
| Dataset | Patients | With disease | Inputs | Where I got it |
|---|---|---|---|---|
| Heart disease | 303 | 138 | 13 | GitHub copy of UCI Cleveland (kb22/Heart-Disease-Prediction) |
| Diabetes | 768 | 268 | 8 | Pima Indians, GitHub copy (jbrownlee/Datasets) |
| Breast cancer | 569 | 212 | 30 | UCI Wisconsin Diagnostic, from scikit-learn |

The heart copy uses different category numbers from UCI, so the code changes them to UCI numbers.

## 3. Method
1. Fill missing values, scale numbers and encode categories.
2. Train four algorithms: Logistic Regression, SVM, Random Forest and XGBoost.
3. Tune their settings using grid search.
4. Test with nested cross-validation (5 folds, 3 times). The patients used for scoring are never
   used to choose the model, its settings or the threshold.
5. Choose a lower threshold using the F2 score, because missing a sick person is usually worse
   than a false alarm.

## 4. Results

ROC-AUC (closer to 1 is better):

| Disease | AUC | Final model |
|---|---|---|
| Heart | 0.910 ± 0.041 | Random Forest |
| Diabetes | 0.827 ± 0.029 | Random Forest |
| Breast cancer | 0.995 ± 0.005 | Logistic Regression |

Recall means the share of sick patients that the model catches.
Precision means the share of flagged patients who are really sick.

| Disease | Recall at 0.5 | Recall, lower threshold | Precision | Missed | False alarms |
|---|---|---|---|---|---|
| Heart | 77% | 94% | 66% | 8 of 138 | 67 of 165 healthy |
| Diabetes | 55% | 92% | 51% | 22 of 268 | 238 of 500 healthy |
| Breast cancer | 96% | 97% | 93% | 6 of 212 | 15 of 357 healthy |

The last four columns use the lower threshold. Counts are averages over the 3 repeats.

## 5. What I observed
- The lower threshold catches many more heart and diabetes cases, but gives many more false alarms.
  About half of the people flagged for diabetes do not have it.
- The four algorithms give very close results, so none is clearly the best.
- Most useful inputs: for heart, the number of major vessels, thallium test and chest pain type.
  For diabetes, glucose and BMI. This does not mean they cause the disease.
- Healthy men were wrongly flagged more often than healthy women (52% and 26%).
  There are only 24 women with heart disease in the data, so this is not certain.

## 6. Limitations
- The datasets are small.
- The diabetes data only includes Pima women.
- The models are not checked by doctors or tested on patients from another place.
- The heart copy has one repeated row, and I did not compare it row by row with UCI.

## 7. Future work
Test on data from another population and explain the result for each patient.
