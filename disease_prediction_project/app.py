"""Web interface. Run: streamlit run app.py"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
FILES = {"Heart disease": "model_heart.joblib", "Diabetes": "model_diabetes.joblib",
         "Breast cancer": "model_breast_cancer.joblib"}
CATEGORICAL = {"sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"}

st.title("Disease Prediction")
st.warning("Student project. Not a medical diagnosis.")
disease = st.selectbox("Disease", list(FILES))
bundle = joblib.load(HERE / FILES[disease])  # only load model files you trust
X = bundle["features"]
st.caption(f"Model: {bundle['name']}. Fields start at typical (median) values; "
           "replace them with the patient’s values.")

with st.form(disease):
    values, columns = {}, st.columns(3)
    for i, col in enumerate(X.columns):
        box = columns[i % 3]
        seen = X[col].dropna()
        if col in CATEGORICAL:
            options = sorted(seen.unique().tolist())
            values[col] = box.selectbox(col, options,
                                        index=options.index(seen.mode()[0]))
        else:
            values[col] = box.number_input(col, min_value=0.0,
                                           value=float(seen.median()), format="%.4f")
    submitted = st.form_submit_button("Predict")

if submitted:
    prob = bundle["model"].predict_proba(pd.DataFrame([values]))[0, 1]
    st.metric("Model risk score", f"{prob:.1%}")
    if prob >= bundle["threshold"]:
        st.error("Flagged: follow up with a doctor.")
    else:
        st.info("Not flagged. This does not rule out disease.")
    st.caption(f"Flagging threshold: {bundle['threshold']:.0%}")
