"""Run: pytest (train the models first)."""
from pathlib import Path

import pandas as pd
import io

import joblib
import pytest
from streamlit.testing.v1 import AppTest

from disease_prediction import load_diabetes, recode_mirror

ROOT = Path(__file__).parents[1]


def test_mirror_is_converted_to_uci_codes():
    row = pd.DataFrame([{"cp": 0, "restecg": 1, "slope": 2, "thal": 2, "ca": 4,
                         "target": 1}])
    out = recode_mirror(row).iloc[0]
    assert (out.cp, out.restecg, out.slope, out.thal) == (4, 0, 1, 3)
    assert pd.isna(out.ca)
    assert out.target == 0  # mirror's 1 means healthy


def test_diabetes_zeros_become_missing():
    X, _, _ = load_diabetes()
    assert (X[["glucose", "insulin", "bmi"]] == 0).sum().sum() == 0


@pytest.mark.parametrize("disease", ["Heart disease", "Diabetes", "Breast cancer"])
def test_app_predicts(disease):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.sidebar.radio[0].set_value(disease).run()
    next(b for b in app.button if b.label == "Predict risk").click().run()
    assert not app.exception
    assert any("Model risk score" in m.value for m in app.markdown)


@pytest.mark.parametrize("disease", ["Heart disease", "Diabetes", "Breast cancer"])
def test_examples_give_low_and_high_scores(disease):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.sidebar.radio[0].set_value(disease).run()
    scores = []
    for name in ["Low-risk example", "High-risk example"]:
        next(b for b in app.button if b.label == name).click().run()
        next(b for b in app.button if b.label == "Predict risk").click().run()
        assert not app.exception
        text = next(m.value for m in app.markdown if "Model risk score" in m.value)
        scores.append(int(text.split('class="score">')[1].split("%")[0]))
    assert scores[0] < 25 < 60 < scores[1]


def app_functions():
    """The helper functions of app.py, without running the page."""
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    start, end = source.index("DATASETS = {"), source.index("st.set_page_config")
    scope = {"pd": pd, "st": __import__("streamlit"), "joblib": joblib}
    exec(source[start:end], scope)
    return scope


def test_csv_screening_scores_each_row_and_rejects_bad_files():
    screen_file = app_functions()["screen_file"]
    bundle = joblib.load(ROOT / "model_heart.joblib")
    X, model, cut = bundle["features"], bundle["model"], bundle["threshold"]
    good = X.head(3).to_csv(index=False)
    out = screen_file(io.StringIO(good), model, X, cut)
    assert len(out) == 3 and out.risk_score.between(0, 1).all()
    for bad in [X.head(2).drop(columns="age"), X.head(2).assign(sex=7),
                X.head(2).assign(age="old")]:
        with pytest.raises(ValueError):
            screen_file(io.StringIO(bad.to_csv(index=False)), model, X, cut)
