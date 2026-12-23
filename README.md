# Disease Prediction from Medical Data

This is my internship project (CodeAlpha, Task 4). It predicts the chance of heart disease,
diabetes and breast cancer from patient data.

It is only for learning. Do not use it for real medical decisions.

## How to run

    pip install -r requirements.txt
    python disease_prediction.py   # trains the models, takes a few minutes
    streamlit run app.py           # opens the web app

To run the tests (after training): `pytest`

## Files

| File | What it does |
|---|---|
| `disease_prediction.py` | Loads data, trains and tests the models |
| `app.py` | Web app |
| `REPORT.md` | Method and results |
| `results.csv` | Scores of all four algorithms |
| `screening.csv` | How many cases are caught and how many false alarms |
| `subgroups.csv` | Heart results for men and women |
| `importance.csv` | Which inputs matter most |
| `roc_curves.png` | ROC curves |

The data downloads on the first run and is saved in the `data/` folder.
