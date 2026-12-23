"""Disease prediction: heart disease, diabetes, breast cancer.
Install: pip install -r requirements.txt
Run:     python disease_prediction.py
Educational project only, not for medical diagnosis."""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import RocCurveDisplay, brier_score_loss, fbeta_score, roc_auc_score
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

HERE = Path(__file__).parent
SEED = 42
REPEATS = 3  # outer cross-validation: 5 folds x REPEATS
UCI_HEART = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
             "heart-disease/processed.cleveland.data")
HEART_MIRROR = ("https://raw.githubusercontent.com/kb22/Heart-Disease-Prediction/"
                "master/dataset.csv")
PIMA = ("https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
        "pima-indians-diabetes.data.csv")
HEART_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
              "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]
# The GitHub copy numbers categories differently; convert them to UCI codes.
MIRROR_TO_UCI = {"cp": {3: 1, 1: 2, 2: 3, 0: 4},
                 "restecg": {1: 0, 2: 1, 0: 2},
                 "slope": {2: 1, 1: 2, 0: 3},
                 "thal": {2: 3, 1: 6, 3: 7, 0: np.nan},  # 0 means missing
                 "ca": {0: 0, 1: 1, 2: 2, 3: 3, 4: np.nan}}  # 4 means missing


def cached(name, url, **kwargs):
    """Download once into data/, then reuse the local copy."""
    path = HERE / "data" / name
    if not path.exists():
        df = pd.read_csv(url, **kwargs)
        path.parent.mkdir(exist_ok=True)
        df.to_csv(path, index=False)
    return pd.read_csv(path, encoding="utf-8-sig")


def recode_mirror(df):
    df = df.copy()
    for col, mapping in MIRROR_TO_UCI.items():
        df[col] = df[col].map(mapping)
    df["target"] = (df["target"] == 0).astype(int)  # mirror labels are inverted
    return df


def load_heart():
    try:
        df = cached("heart_uci.csv", UCI_HEART, names=HEART_COLS, na_values="?")
        source = "UCI Cleveland"
    except OSError:
        df = recode_mirror(cached("heart_mirror.csv", HEART_MIRROR, encoding="utf-8-sig"))
        source = "GitHub copy of UCI Cleveland (converted to UCI codes)"
    y = (df.pop("target") > 0).astype(int)
    return df, y, source


def load_diabetes():
    cols = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
            "insulin", "bmi", "pedigree", "age", "target"]
    df = cached("pima.csv", PIMA, names=cols)
    if list(df.columns) != cols:  # cached copy saved without a header
        df = pd.read_csv(HERE / "data" / "pima.csv", names=cols)
    y = df.pop("target")
    df[cols[1:6]] = df[cols[1:6]].replace(0, np.nan)  # 0 means missing here
    return df, y, "Pima Indians, GitHub copy"


def load_cancer():
    data = load_breast_cancer(as_frame=True)
    y = (data.target == 0).astype(int)  # 1 = malignant
    return data.data, y, "UCI Wisconsin Diagnostic (scikit-learn)"


def make_preprocessor(X):
    cat = [c for c in ["cp", "restecg", "slope", "thal"] if c in X.columns]
    num = [c for c in X.columns if c not in cat]
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


MODELS = {
    "Logistic Regression": (LogisticRegression(max_iter=5000),
                            {"model__C": [0.01, 0.1, 1, 10]}),
    "SVM": (CalibratedClassifierCV(SVC(), ensemble=False),
            {"model__estimator__C": [0.1, 1, 10],
             "model__estimator__gamma": ["scale", 0.01]}),
    "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=SEED),
                      {"model__max_depth": [4, 8, None],
                       "model__min_samples_leaf": [1, 4]}),
    "XGBoost": (XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=1),
                {"model__max_depth": [2, 4], "model__n_estimators": [100, 250],
                 "model__learning_rate": [0.03, 0.1]}),
}
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)


def fit_best(X, y):
    """Tune all models on (X, y) and pick one by cross-validated ROC-AUC."""
    searches = {}
    for name, (model, grid) in MODELS.items():
        pipe = Pipeline([("prep", make_preprocessor(X)), ("model", clone(model))])
        searches[name] = GridSearchCV(pipe, grid, cv=CV, scoring="roc_auc",
                                      n_jobs=-1).fit(X, y)
    return max(searches, key=lambda n: searches[n].best_score_), searches


def pick_threshold(model, X, y):
    """Flagging cut-off with the best F2 score (favours recall), training data only."""
    oof = cross_val_predict(model, X, y, cv=CV, method="predict_proba")[:, 1]
    cuts = np.arange(0.05, 0.61, 0.01)
    return float(max(cuts, key=lambda t: fbeta_score(y, oof >= t, beta=2)))


def evaluate(X, y):
    """Nested cross-validation: every choice is made without the scored patients."""
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=REPEATS, random_state=SEED)
    folds, importances, preds = [], [], []
    for i, (tr, te) in enumerate(outer.split(X, y)):
        X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        chosen, searches = fit_best(X_tr, y_tr)
        model = searches[chosen].best_estimator_
        cut = pick_threshold(model, X_tr, y_tr)
        prob = model.predict_proba(X_te)[:, 1]
        for name, s in searches.items():
            p = s.predict_proba(X_te)[:, 1]
            folds.append({"model": name, "auc": roc_auc_score(y_te, p),
                          "brier": brier_score_loss(y_te, p)})
        preds.append(pd.DataFrame({
            "repeat": i // 5, "row": te, "y": y_te.values, "prob": prob,
            "flag": prob >= cut, "flag_default": prob >= 0.5}))
        folds.append({"model": "Selected", "auc": roc_auc_score(y_te, prob),
                      "brier": brier_score_loss(y_te, prob)})
        imp = permutation_importance(model, X_te, y_te, scoring="roc_auc",
                                     n_repeats=5, random_state=SEED)
        importances.append(imp.importances_mean)
    return (pd.DataFrame(folds), pd.concat(preds),
            pd.Series(np.mean(importances, axis=0), index=X.columns))


def rates(preds, column):
    """Recall, precision, false-alarm rate: mean and spread over the repeats."""
    out = []
    for _, p in preds.groupby("repeat"):
        flag, y = p[column].astype(bool), p.y.astype(bool)
        out.append({"recall": (flag & y).sum() / y.sum(),
                    "precision": (flag & y).sum() / max(flag.sum(), 1),
                    "false_alarm_rate": (flag & ~y).sum() / (~y).sum(),
                    "missed_cases": (~flag & y).sum(),
                    "false_alarms": (flag & ~y).sum()})
    return pd.DataFrame(out)


def main():
    results, screening, factors, groups = [], [], [], []
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    loaders = {"Heart": load_heart, "Diabetes": load_diabetes,
               "Breast Cancer": load_cancer}
    for ax, (name, loader) in zip(axes, loaders.items()):
        X, y, source = loader()
        print(f"{name}: {len(y)} patients, {y.sum()} positive, source: {source}")
        folds, preds, importance = evaluate(X, y)
        for model_name, f in folds.groupby("model", sort=False):
            results.append({"dataset": name, "model": model_name,
                            "auc": f.auc.mean(), "auc_sd": f.auc.std(),
                            "brier": f.brier.mean()})
        for column, label in [("flag_default", "0.5"), ("flag", "tuned")]:
            r = rates(preds, column)
            screening.append({"dataset": name, "threshold_type": label,
                              **r.mean().to_dict(), "recall_min": r.recall.min(),
                              "recall_max": r.recall.max(), "patients": len(y)})
        if "sex" in X.columns:
            sex = X.sex.values[preds.row]
            for code, group in [(0, "female"), (1, "male")]:
                p = preds[sex == code]
                groups.append({"dataset": name, "group": group,
                               "patients": int((X.sex == code).sum()),
                               "positives": int(y[X.sex == code].sum()),
                               **rates(p, "flag")[["recall", "false_alarm_rate"]].mean()})
        factors += [{"dataset": name, "feature": k, "auc_drop": v}
                    for k, v in importance.sort_values(ascending=False).items()]
        for repeat, p in preds.groupby("repeat"):
            RocCurveDisplay.from_predictions(p.y, p.prob, ax=ax, name=f"repeat {repeat + 1}")
        ax.set_title(name)

        # Final model: same procedure, using every patient
        best, searches = fit_best(X, y)
        model = searches[best].best_estimator_
        cut = pick_threshold(model, X, y)
        file = HERE / f"model_{name.lower().replace(' ', '_')}.joblib"
        joblib.dump({"model": model, "threshold": cut, "name": best, "features": X,
                     "source": source, "sklearn": sklearn.__version__,
                     "importance": importance}, file)
        screening[-1]["final_model"], screening[-1]["final_threshold"] = best, cut
        print(f"  final model: {best}, threshold {cut:.2f}")

    for filename, rows in [("results.csv", results), ("screening.csv", screening),
                           ("importance.csv", factors), ("subgroups.csv", groups)]:
        table = pd.DataFrame(rows)
        table.round(4).to_csv(HERE / filename, index=False)
        if filename != "importance.csv":
            print(table.round(3).to_string(index=False))
    fig.tight_layout()
    fig.savefig(HERE / "roc_curves.png", dpi=150)


if __name__ == "__main__":
    main()
