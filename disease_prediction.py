"""Disease prediction: heart disease, diabetes, breast cancer.
Install: pip install pandas "scikit-learn<1.11" xgboost matplotlib joblib
Run:     python disease_prediction.py
Educational project only, not for medical diagnosis."""
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (RocCurveDisplay, accuracy_score, confusion_matrix,
                             f1_score, fbeta_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", message=".*probability.*", category=FutureWarning)
SEED = 42
UCI_HEART = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
             "heart-disease/processed.cleveland.data")
HEART_MIRROR = ("https://raw.githubusercontent.com/kb22/Heart-Disease-Prediction/"
                "master/dataset.csv")
PIMA = ("https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
        "pima-indians-diabetes.data.csv")


def load_heart():
    cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]
    try:
        df = pd.read_csv(UCI_HEART, names=cols, na_values="?")
        y = (df.pop("target") > 0).astype(int)
        print("Heart data: UCI Cleveland")
    except OSError:
        df = pd.read_csv(HEART_MIRROR, encoding="utf-8-sig")
        y = (df.pop("target") == 0).astype(int)  # mirror labels are inverted
        print("Heart data: GitHub mirror (UCI unreachable; codes differ from UCI)")
        df["ca"] = df["ca"].replace(4, np.nan)      # 4 means missing
        df["thal"] = df["thal"].replace(0, np.nan)  # 0 means missing
    return df, y


def load_diabetes():
    cols = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
            "insulin", "bmi", "pedigree", "age", "target"]
    df = pd.read_csv(PIMA, names=cols)
    y = df.pop("target")
    zero_is_missing = cols[1:6]
    df[zero_is_missing] = df[zero_is_missing].replace(0, np.nan)
    return df, y


def load_cancer():
    data = load_breast_cancer(as_frame=True)  # UCI Wisconsin Diagnostic
    return data.data, (data.target == 0).astype(int)  # 1 = malignant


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
    "SVM": (SVC(probability=True, random_state=SEED),
            {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01]}),
    "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=SEED),
                      {"model__max_depth": [4, 8, None],
                       "model__min_samples_leaf": [1, 4]}),
    "XGBoost": (XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=1),
                {"model__max_depth": [2, 4], "model__n_estimators": [100, 250],
                 "model__learning_rate": [0.03, 0.1]}),
}


def main():
    results, screening = [], []
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    loaders = {"Heart": load_heart, "Diabetes": load_diabetes,
               "Breast Cancer": load_cancer}
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, (name, loader) in zip(axes, loaders.items()):
        X, y = loader()
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=SEED)
        best_score, best_model, best_name = -1, None, None

        for model_name, (model, grid) in MODELS.items():
            pipe = Pipeline([("prep", make_preprocessor(X)), ("model", model)])
            search = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc")
            search.fit(X_tr, y_tr)
            prob = search.predict_proba(X_te)[:, 1]
            pred = (prob >= 0.5).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
            results.append({
                "dataset": name, "model": model_name,
                "cv_auc": search.best_score_,
                "test_auc": roc_auc_score(y_te, prob),
                "accuracy": accuracy_score(y_te, pred),
                "precision": precision_score(y_te, pred),
                "recall": recall_score(y_te, pred),
                "f1": f1_score(y_te, pred), "missed_cases": fn, "false_alarms": fp})
            RocCurveDisplay.from_predictions(y_te, prob, name=model_name, ax=ax)
            if search.best_score_ > best_score:  # choose by CV, never by test set
                best_score, best_model, best_name = (
                    search.best_score_, search.best_estimator_, model_name)

        # Screening threshold: chosen on training data only, favouring recall (F2)
        oof = cross_val_predict(best_model, X_tr, y_tr, cv=cv,
                                method="predict_proba")[:, 1]
        cuts = np.arange(0.10, 0.61, 0.01)
        cut = float(max(cuts, key=lambda t: fbeta_score(y_tr, oof >= t, beta=2)))
        prob = best_model.predict_proba(X_te)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_te, prob >= cut).ravel()
        screening.append({"dataset": name, "model": best_name, "threshold": cut,
                          "recall": tp / (tp + fn), "precision": tp / (tp + fp),
                          "missed_cases": fn, "false_alarms": fp,
                          "test_patients": len(y_te)})
        ax.set_title(name)
        file = f"model_{name.lower().replace(' ', '_')}.joblib"
        joblib.dump({"model": best_model, "threshold": cut, "name": best_name,
                     "features": X_tr}, file)
        print(f"{name}: selected {best_name} -> {file}")
        sample = X_te.iloc[[0]]
        print(f"  sample patient risk score: {best_model.predict_proba(sample)[0, 1]:.1%}"
              f" (actual: {y_te.iloc[0]})")

    table = pd.DataFrame(results)
    print(table.round(3).to_string(index=False))
    table.round(4).to_csv("results.csv", index=False)
    screen = pd.DataFrame(screening)
    print(screen.round(3).to_string(index=False))
    screen.round(4).to_csv("screening.csv", index=False)
    fig.tight_layout()
    fig.savefig("roc_curves.png", dpi=150)


if __name__ == "__main__":
    main()
