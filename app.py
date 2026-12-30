"""Web interface. Run: streamlit run app.py"""
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st
from sklearn.datasets import load_breast_cancer

HERE = Path(__file__).parent
DATASETS = {"Heart disease": "Heart", "Diabetes": "Diabetes",
            "Breast cancer": "Breast Cancer"}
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


# Sample values for demonstrations, not real patients
EXAMPLES = {
    "Heart disease": {
        "Low-risk example": dict(age=35, sex=0, cp=2, exang=0, trestbps=115, chol=190, fbs=0,
                                 restecg=0, thalach=178, oldpeak=0.0, slope=1, ca=0, thal=3),
        "High-risk example": dict(age=63, sex=1, cp=4, exang=1, trestbps=150, chol=290, fbs=0,
                                  restecg=2, thalach=115, oldpeak=2.6, slope=2, ca=2, thal=7)},
    "Diabetes": {
        "Low-risk example": dict(pregnancies=1, glucose=90, blood_pressure=68, skin_thickness=22,
                                 insulin=80, bmi=23.5, pedigree=0.25, age=24),
        "High-risk example": dict(pregnancies=6, glucose=175, blood_pressure=84,
                                  skin_thickness=35, insulin=220, bmi=36.8, pedigree=0.75,
                                  age=50)},
}


def typical(X, col):
    """The most common category, or the median of a measurement."""
    seen = X[col].dropna()
    if col in CHOICES:
        return seen.mode()[0]
    return (int if col in WHOLE else float)(round(seen.median(), 4))


def start_value(X, col):
    # Often-missing measurements start blank instead of at a made-up value
    return None if col not in CHOICES and X[col].isna().mean() > 0.02 else typical(X, col)


def examples(disease, X):
    if disease in EXAMPLES:
        return EXAMPLES[disease]
    # Breast cancer: middle values of the benign and malignant cases
    data = load_breast_cancer(as_frame=True)
    return {name: {c: float(f"{v:.4g}") for c, v in data.data[data.target == code].median().items()}
            for name, code in [("Low-risk example", 1), ("High-risk example", 0)]}


@st.cache_resource
def load_bundle(path, modified):
    """Load a saved model once. A retrained file has a new time, so it is read again."""
    return joblib.load(path)  # only load model files you trust


@st.cache_data
def load_table(path, modified):
    return pd.read_csv(path)


def report(disease, row, prob, cut):
    """Plain text summary of one prediction."""
    lines = [f"{disease} risk report", "Student project. Not a medical diagnosis.", "",
             f"Model risk score: {prob:.0%}",
             f"Result: {'Flagged' if prob >= cut else 'Not flagged'} (flagging level {cut:.0%})",
             "", "Inputs"]
    for col, value in row.iloc[0].items():
        if pd.isna(value):
            shown = "not measured"
        elif col in CHOICES:
            shown = CHOICES[col][int(value)]
        else:
            shown = f"{value:g}"
        lines.append(f"- {label(col)}: {shown}")
    return "\n".join(lines) + "\n"


def screen_file(file, model, X, cut):
    """Score every row of an uploaded CSV. Raises ValueError with a readable message."""
    try:
        data = pd.read_csv(file, nrows=1001)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        raise ValueError("This file could not be read as a CSV.")
    missing = [c for c in X.columns if c not in data.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    if not 0 < len(data) <= 1000:
        raise ValueError("The file must have between 1 and 1000 patients.")
    raw = data[list(X.columns)]
    rows = raw.apply(pd.to_numeric, errors="coerce").astype(float)
    for col in X.columns:
        bad = (rows[col].isna() & raw[col].notna()) | (rows[col] < 0) | (rows[col] == float("inf"))
        if col in CHOICES:
            bad |= rows[col].notna() & ~rows[col].isin(list(CHOICES[col]))
        if bad.any():
            raise ValueError(f"Invalid value in column {col}, row {bad.idxmax() + 2}.")
    out = rows.copy()
    prob = model.predict_proba(rows)[:, 1]
    out.insert(0, "result", ["Flagged" if p >= cut else "Not flagged" for p in prob])
    out.insert(0, "risk_score", prob.round(3))
    out.insert(0, "patient", range(1, len(out) + 1))
    outside = sum(((rows[c] < X[c].min()) | (rows[c] > X[c].max())).astype(int)
                  for c in X.columns if c not in CHOICES)
    out["inputs_outside_training_range"] = outside
    return out


def fill(disease, X, values):
    """Button callback: put these values into the form."""
    for col in X.columns:
        st.session_state[f"{disease}-{col}"] = (
            start_value(X, col) if values is None else values[col])


def effects(model, X, row):
    """Change in score caused by each input, compared with a typical value in its place."""
    changed = pd.concat([row] * len(X.columns), ignore_index=True)
    for i, col in enumerate(X.columns):
        changed.loc[i, col] = typical(X, col)
    score = model.predict_proba(row)[0, 1]
    change = pd.Series(score - model.predict_proba(changed)[:, 1], index=X.columns)
    change = change[change.abs() >= 0.01]
    return change.reindex(change.abs().sort_values(ascending=False).index).head(5)


def field(box, disease, X, col):
    """Draw one input and return its value."""
    key = f"{disease}-{col}"
    st.session_state.setdefault(key, start_value(X, col))
    if col in CHOICES:
        return box.selectbox(label(col), list(CHOICES[col]), key=key,
                             format_func=CHOICES[col].get)
    kind = int if col in WHOLE else float
    return box.number_input(label(col), min_value=kind(0), key=key, value=None,
                            placeholder="not measured",
                            format="%d" if kind is int else "%.4g")


def groups(X):
    """Split the inputs into tabs so long forms stay readable."""
    if "mean radius" in X.columns:
        return {"Average values": [c for c in X.columns if c.startswith("mean ")],
                "Variation": [c for c in X.columns if c.endswith(" error")],
                "Largest values": [c for c in X.columns if c.startswith("worst ")]}
    if "cp" in X.columns:
        personal = ["age", "sex", "cp", "exang"]
        tests = [c for c in X.columns if c not in personal]
        return {"Patient and symptoms": personal, "Test results": tests}
    return {"Patient details": list(X.columns)}


st.set_page_config(page_title="Disease Prediction", page_icon="🩺", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 3.5rem; max-width: 1150px;}
.hero {background: linear-gradient(120deg, #0f4c5c, #0f766e); color: #fff;
       padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;}
.hero h1 {color: #fff; font-size: 1.9rem; margin: 0; padding: 0;}
[data-testid="stForm"] {background: #fff; box-shadow: 0 2px 10px #17252a0d;}
.result {box-shadow: 0 2px 10px #17252a14;}
.stButton button, .stDownloadButton button {font-weight: 600;}
.hero p {margin: .35rem 0 0; opacity: .9;}
.result {background: #fff; border-radius: 14px; padding: 1.3rem 1.5rem;
         border: 1px solid #dde5e8; border-top: 6px solid var(--tone);}
.result .score {font-size: 3rem; font-weight: 700; color: var(--tone); line-height: 1.1;}
.result .status {font-weight: 600; margin-bottom: .9rem;}
.bar {position: relative; height: 10px; border-radius: 6px; background: #e6edef;}
.bar div {height: 100%; border-radius: 6px; background: var(--tone);}
.bar span {position: absolute; top: -4px; width: 3px; height: 18px; background: #17252a;}
.factor {font-size: .9rem; margin-bottom: .7rem; --tone: #0f766e;}
.factor .bar {margin-top: .25rem;}
.st-key-footer {position: fixed; bottom: 1rem; width: 15rem;}
.effect {display: flex; justify-content: space-between; gap: .8rem; font-size: .9rem; margin-bottom: .4rem;}
.effect b {white-space: nowrap;}
.note {font-size: .85rem; color: #52666e; margin-top: .8rem;}
</style>
<div class="hero">
  <h1>Disease Prediction</h1>
  <p>Estimate the risk of heart disease, diabetes and breast cancer from patient data.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.subheader("Choose a test")
    icons = {"Heart disease": "❤️", "Diabetes": "🩸", "Breast cancer": "🎗️"}
    disease = st.radio("Disease", list(FILES), label_visibility="collapsed",
                       format_func=lambda name: f"{icons[name]}  {name}")
    st.divider()
    st.warning("Student project. Not a medical diagnosis.")

path = HERE / FILES[disease]
if not path.exists():
    st.error("No saved model yet. Run: python disease_prediction.py")
    st.stop()
bundle = load_bundle(str(path), path.stat().st_mtime)
if bundle.get("sklearn") != sklearn.__version__:
    st.error("This model was saved with a different library version. Retrain it first.")
    st.stop()
X = bundle["features"]

results, screening = [load_table(str(HERE / f), (HERE / f).stat().st_mtime)
                      for f in ["results.csv", "screening.csv"]]
results = results[results.dataset == DATASETS[disease]]
tuned = screening[(screening.dataset == DATASETS[disease])
                  & (screening.threshold_type == "tuned")].iloc[0]
auc = results[results.model == "Selected"].auc.iloc[0]

if disease == "Diabetes":
    st.info("This model was trained only on Pima women aged 21 and over.")
single, many = st.tabs([":material/person: One patient", ":material/groups: Many patients (CSV)"])

with single:
    st.caption("Fields start at typical values. Replace them with the patient\u2019s values "
               "and leave blank what was not measured.")
    buttons = st.columns(3)
    for box, (name, sample) in zip(buttons, examples(disease, X).items()):
        box.button(name, on_click=fill, args=(disease, X, sample), width="stretch")
    buttons[2].button("Reset", on_click=fill, args=(disease, X, None), width="stretch")

    left, right = st.columns([2, 1], gap="large")
    with left, st.form(disease):
        values = {}
        sections = groups(X)
        for tab, cols in zip(st.tabs(list(sections)), sections.values()):
            boxes = tab.columns(2)
            for i, col in enumerate(cols):
                values[col] = field(boxes[i % 2], disease, X, col)
        submitted = st.form_submit_button("Predict risk", type="primary",
                                          width="stretch")
    with right:
        if not submitted:
            with st.container(border=True):
                st.markdown("**Result**")
                st.write("Fill in the details and press **Predict risk**.")
        else:
            row = pd.DataFrame([values], columns=X.columns).astype(float)
            outside = [label(c) for c in X.columns if c not in CHOICES
                       and pd.notna(row[c][0])
                       and not X[c].min() <= row[c][0] <= X[c].max()]
            prob = bundle["model"].predict_proba(row)[0, 1]
            cut = bundle["threshold"]
            flagged = prob >= cut
            tone = "#b42318" if flagged else "#0f766e"
            status = ("Flagged: follow up with a doctor" if flagged
                      else "Not flagged")
            st.markdown(f"""
<div class="result" style="--tone: {tone}">
  <div>Model risk score</div>
  <div class="score">{prob:.0%}</div>
  <div class="status">{status}</div>
  <div class="bar"><div style="width: {prob:.0%}"></div>
<span style="left: {cut:.0%}"></span></div>
  <div class="note">The black line is the flagging level ({cut:.0%}). It is set low to
  miss fewer cases, so many flagged people do not have the disease. A result that is
  not flagged does not rule out disease.</div>
</div>""", unsafe_allow_html=True)
            if outside:
                st.warning("Outside the range seen in training, so the score is "
                           "unreliable: " + ", ".join(outside))
            st.download_button("Download report", report(disease, row, prob, cut),
                               "risk_report.txt", "text/plain", width="stretch",
                               icon=":material/description:", on_click="ignore")
            change = effects(bundle["model"], X, row)
            with st.container(border=True):
                st.markdown("**What affected this score**")
                if change.empty:
                    st.caption("No single input changes the score much.")
                else:
                    st.markdown("".join(
                        f'<div class="effect"><span>{label(name)}</span>'
                        f'<b style="color: {"#b42318" if v > 0 else "#0f766e"}">'
                        f'{"raised" if v > 0 else "lowered"} {abs(v) * 100:.0f} points</b></div>'
                        for name, v in change.items()), unsafe_allow_html=True)
                    st.caption("Each input is compared with a typical value. Inputs work together, "
                               "so these do not add up to the score and do not show cause.")

with many:
    st.write("Screen up to 1000 patients at once. Download the template, add one patient "
             "per row and upload it. Leave a cell empty if it was not measured.")
    template = pd.DataFrame(list(examples(disease, X).values()), columns=X.columns)
    st.download_button("Download template", template.to_csv(index=False),
                       "patients_template.csv", "text/csv", icon=":material/download:")
    coded = [c for c in X.columns if c in CHOICES]
    if coded:
        with st.expander("Codes used in the file"):
            for col in coded:
                st.markdown(f"**{col}** ({label(col)}): "
                            + ", ".join(f"{k} = {v}" for k, v in CHOICES[col].items()))
    upload = st.file_uploader("Upload patient file", type="csv", key=f"{disease}-upload")
    if upload:
        try:
            table = screen_file(upload, bundle["model"], X, bundle["threshold"])
        except ValueError as problem:
            st.error(str(problem))
        else:
            first, second = st.columns(2)
            first.metric("Patients", len(table))
            second.metric("Flagged", int((table.result == "Flagged").sum()))
            st.dataframe(table.sort_values("risk_score", ascending=False), hide_index=True,
                         width="stretch", column_config={"risk_score": st.column_config.ProgressColumn(
                             "Risk score", min_value=0, max_value=1, format="percent")})
            st.download_button("Download results", table.to_csv(index=False),
                               "screening_results.csv", "text/csv", type="primary",
                               icon=":material/download:")


@st.dialog("Model performance", width="large")
def show_performance():
    cards = st.columns(4)
    for box, (title, value) in zip(cards, [
            ("Model", bundle["name"]), ("ROC-AUC", f"{auc:.3f}"),
            ("Cases caught (recall)", f"{tuned.recall:.0%}"),
            ("Correct flags (precision)", f"{tuned.precision:.0%}")]):
        with box.container(border=True):
            st.caption(title)
            st.markdown(f"**{value}**")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Algorithms compared**")
        table = results[results.model != "Selected"][["model", "auc", "brier"]]
        table.columns = ["Algorithm", "ROC-AUC", "Brier score"]
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("Higher ROC-AUC is better. Lower Brier score is better.")
    with right:
        st.markdown("**Most important inputs**")
        top = bundle["importance"].sort_values(ascending=False).head(6)
        largest = max(top.max(), 1e-9)
        st.markdown("".join(
            f'<div class="factor">{label(name)}<div class="bar">'
            f'<div style="width: {max(value, 0) / largest:.0%}"></div></div></div>'
            for name, value in top.items()), unsafe_allow_html=True)
        st.caption("How much ROC-AUC drops when an input is shuffled. "
                   "This does not show cause.")


@st.dialog("About")
def show_about():
    st.markdown(f"""
**Data:** {bundle['source']}, {len(X)} patients.

**Method:** Logistic Regression, SVM, Random Forest and XGBoost are compared using
nested cross-validation.

**Limits:** the dataset is small and the model has not been clinically validated.
""")


with st.sidebar.container(key="footer"):
    first, second = st.columns([3, 2])
    if first.button("Performance", key="performance", type="tertiary"):
        show_performance()
    if second.button("About", key="about", type="tertiary"):
        show_about()
