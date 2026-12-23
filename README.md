# Disease Prediction from Medical Data
Student project. Not for medical use.

    pip install -r requirements.txt
    python disease_prediction.py   # train, evaluate, save models (several minutes)
    pytest                         # checks, after training
    streamlit run app.py           # web interface

Outputs: `results.csv` (algorithms compared), `screening.csv` (recall and false alarms),
`subgroups.csv` (heart results by sex), `importance.csv`, `roc_curves.png`, `model_*.joblib`.

Data is downloaded on the first run and kept in `data/`. Heart data comes from UCI, or
from a GitHub copy if UCI is unreachable; the copy is converted to UCI category codes.
Delete `data/` to download again. Retrain after changing library versions.
