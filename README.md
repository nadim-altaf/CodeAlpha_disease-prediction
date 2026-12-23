# Disease Prediction from Medical Data

Predicts the risk of heart disease, diabetes and breast cancer from patient data.
Four algorithms are compared: Logistic Regression, SVM, Random Forest and XGBoost.
For learning only, not for medical use.

![App screenshot](screenshot.png)

## Run

Needs Python 3.12 or newer.

    pip install -r requirements.txt
    python disease_prediction.py   # train and test
    streamlit run app.py           # web app
    pytest                         # tests
