"""Web interface. Run: streamlit run app.py"""
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st

HERE = Path(__file__).parent
FILES = {"Heart disease": "model_heart.joblib", "Diabetes": "model_diabetes.joblib",
         "Breast cancer": "model_breast_cancer.joblib"}
LABELS = {
    "age": "Age (years)", "sex": "Sex", "cp": "Chest pain type",
    "trestbps": "Resting blood pressure (mm Hg)", "chol": "Cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar above 120 mg/dl", "restecg": "Resting ECG",
    "thalach": "Maximum heart rate", "exang": "Chest pain on exercise",
    "oldpeak": "ST depression on exercise", "slope": "Slope of exercise ST segment",
    "ca": "Major vessels seen on fluoroscopy", "thal": "Thallium stress test",
    "pregnancies": "Pregnancies", "glucose": "Glucose, 2-hour test (mg/dl)",
    "blood_pressure": "Diastolic blood pressure (mm Hg)",
    "skin_thickness": "Triceps skin fold (mm)", "insulin": "2-hour insulin (µU/ml)",
    "bmi": "Body mass index", "pedigree": "Diabetes pedigree score",
}
YES_NO = {0: "No", 1: "Yes"}
CHOICES = {
    "sex": {0: "Female", 1: "Male"},
    "cp": {1: "Typical angina", 2: "Atypical angina", 3: "Non-anginal pain",
           4: "No symptoms"},
    "fbs": YES_NO, "exang": YES_NO,
    "restecg": {0: "Normal", 1: "ST-T abnormality", 2: "Left ventricular hypertrophy"},
    "slope": {1: "Upsloping", 2: "Flat", 3: "Downsloping"},
    "ca": {0: "0", 1: "1", 2: "2", 3: "3"},
    "thal": {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"},
}
WHOLE = {"age", "trestbps", "chol", "thalach", "pregnancies", "glucose",
         "blood_pressure", "skin_thickness", "insulin"}


def label(col):
    return LABELS.get(col, col.capitalize())


st.title("Disease Prediction")
st.warning("Student project. Not a medical diagnosis.")
disease = st.selectbox("Disease", list(FILES))
path = HERE / FILES[disease]
if not path.exists():
    st.error("No saved model yet. Run: python disease_prediction.py")
    st.stop()
bundle = joblib.load(path)  # only load model files you trust
if bundle.get("sklearn") != sklearn.__version__:
    st.error("This model was saved with a different library version. Retrain it first.")
    st.stop()
X = bundle["features"]
if disease == "Diabetes":
    st.caption("Trained only on Pima women aged 21 and over.")
st.caption(f"Model: {bundle['name']}. Data: {bundle['source']}. Fields start at typical "
           "values; replace them with the patient’s. Leave blank what was not measured.")

with st.form(disease):
    values, columns = {}, st.columns(2 if len(X.columns) < 20 else 3)
    for i, col in enumerate(X.columns):
        box = columns[i % len(columns)]
        seen = X[col].dropna()
        key = f"{disease}-{col}"
        if col in CHOICES:
            options = list(CHOICES[col])
            values[col] = box.selectbox(label(col), options, key=key,
                                        index=options.index(seen.mode()[0]),
                                        format_func=CHOICES[col].get)
            continue
        # Often-missing measurements start blank instead of at a made-up value
        blank = X[col].isna().mean() > 0.02
        kind = int if col in WHOLE else float
        values[col] = box.number_input(
            label(col), min_value=kind(0), key=key,
            value=None if blank else kind(round(seen.median(), 4)),
            placeholder="not measured",
            format="%d" if kind is int else "%.4g")
    submitted = st.form_submit_button("Predict")

if submitted:
    row = pd.DataFrame([values], columns=X.columns).astype(float)
    outside = [label(c) for c in X.columns if c not in CHOICES
               and pd.notna(row[c][0]) and not X[c].min() <= row[c][0] <= X[c].max()]
    if outside:
        st.warning("Outside the range seen in training, so the score is unreliable: "
                   + ", ".join(outside))
    prob = bundle["model"].predict_proba(row)[0, 1]
    st.metric("Model risk score", f"{prob:.0%}")
    if prob >= bundle["threshold"]:
        st.error("Flagged: follow up with a doctor.")
    else:
        st.info("Not flagged. This does not rule out disease.")
    st.caption(f"Flagging threshold: {bundle['threshold']:.0%}. It is set low to miss "
               "fewer cases, so many flagged people do not have the disease.")

with st.expander("What this model relies on most"):
    top = bundle["importance"].sort_values(ascending=False).head(6)
    st.bar_chart(top.rename(index=label), horizontal=True)
    st.caption("Drop in ROC-AUC when a field is shuffled. This describes the model "
               "overall, not this patient, and does not show cause.")
