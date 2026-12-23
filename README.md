# Disease Prediction from Medical Data

A web app that estimates the risk of heart disease, diabetes and breast cancer from patient data.
Built for CodeAlpha internship Task 4.

![App screenshot](screenshot.png)

## Features
- Risk score for three diseases, with a clear flagged / not flagged result
- Four algorithms compared: Logistic Regression, SVM, Random Forest and XGBoost
- Nested cross-validation for fair testing
- Warning when an input is outside the range seen in training
- Model performance and important inputs for each disease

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

## Limitations
The datasets are small, the diabetes data covers only Pima women, and the models are not
clinically validated. This project is for learning only and is not a medical diagnosis.
