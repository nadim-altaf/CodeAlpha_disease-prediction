# Disease Prediction from Medical Data

A web app that estimates the risk of heart disease, diabetes and breast cancer from patient data.
Built for CodeAlpha internship Task 4.

![App screenshot](screenshot.png)

## Features
- Risk score for three diseases, with a clear flagged / not flagged result
- Four algorithms compared: Logistic Regression, SVM, Random Forest and XGBoost
- Nested cross-validation for fair testing
- Shows which inputs raised or lowered each score
- One-click low-risk and high-risk examples
- Screen many patients at once from a CSV file
- Download a report or the screening results
- Warning when an input is outside the range seen in training
- Model performance and important inputs for each disease

## Example predictions
These are sample inputs entered in the app to show how it works. They are not real patients
and do not measure accuracy. Click an image to see all the values.

| Disease | Low risk example | High risk example |
|---|---|---|
| Heart disease | <a href="screenshots/heart_low.png"><img src="screenshots/heart_low.png" width="320" alt="Heart disease low risk example"></a> 6%, not flagged | <a href="screenshots/heart_high.png"><img src="screenshots/heart_high.png" width="320" alt="Heart disease high risk example"></a> 97%, flagged |
| Diabetes | <a href="screenshots/diabetes_low.png"><img src="screenshots/diabetes_low.png" width="320" alt="Diabetes low risk example"></a> 3%, not flagged | <a href="screenshots/diabetes_high.png"><img src="screenshots/diabetes_high.png" width="320" alt="Diabetes high risk example"></a> 74%, flagged |
| Breast cancer | <a href="screenshots/cancer_low.png"><img src="screenshots/cancer_low.png" width="320" alt="Breast cancer low risk example"></a> 1%, not flagged | <a href="screenshots/cancer_high.png"><img src="screenshots/cancer_high.png" width="320" alt="Breast cancer high risk example"></a> 99%, flagged |

## Datasets
| Disease | Patients | Inputs | Source |
|---|---|---|---|
| Heart disease | 303 | 13 | UCI Cleveland (GitHub copy) |
| Diabetes | 768 | 8 | Pima Indians (GitHub copy) |
| Breast cancer | 569 | 30 | UCI Wisconsin Diagnostic (scikit-learn) |

## Results
| Disease | Final model | ROC-AUC | Recall | Precision |
|---|---|---|---|---|
| Heart disease | Random Forest | 0.910 | 94% | 66% |
| Diabetes | Random Forest | 0.827 | 92% | 51% |
| Breast cancer | Logistic Regression | 0.995 | 97% | 93% |

The flagging threshold is set low so that fewer sick patients are missed. This also gives
more false alarms. The four algorithms perform very closely. See [REPORT.md](REPORT.md) for details.

## Run
Needs Python 3.12 or newer.

    git clone https://github.com/nadim-altaf/CodeAlpha_disease-prediction.git
    cd CodeAlpha_disease-prediction
    pip install -r requirements.txt
    streamlit run app.py

To train the models again: `python disease_prediction.py`

To run the tests: `pytest`

## Project structure
| File | Purpose |
|---|---|
| `app.py` | Web app |
| `disease_prediction.py` | Training and testing |
| `tests/` | Tests |
| `model_*.joblib` | Saved models |
| `results.csv`, `screening.csv` | Model scores |
| `subgroups.csv`, `importance.csv` | Results by sex and important inputs |
| `roc_curves.png` | ROC curves |

## Scope and future work
This is a learning project built on public research datasets and is not for medical diagnosis.
The diabetes model is based on data from Pima women only. Next steps would be testing on larger,
more varied patient data and clinical validation.
