# Student Achievement ML (Team: The Neural Five, Project: Achievement Project)

Predict a student's `Achievement_Level` (Low / Medium / High) from 20 student features. Metric: macro-F1. The full write-up is in `REPORT.md`.

**Best result on the test file:** Logistic Regression, macro-F1 0.969 (SVM 0.967).

## Setup

Python 3.15.2. Pinned library versions are in `requirements.txt`.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Structure

| Folder / file | Content |
|---|---|
| `data/` | training and test files |
| `src/` | shared code: cleaning and pipeline (`data_utils.py`), evaluation, plots, feature selection |
| `notebooks/` | `01` EDA and preprocessing, `03` visualization and feature selection, `04` Logistic Regression and SVM, `05` KNN and Decision Tree, `06` final evaluation, `07` enhancements |
| `outputs/` | result tables, saved models (`*.joblib`), `metrics.json`, section reports |
| `figures/` | every figure used in the report |
| `REPORT.md` | final report |

## Running

Run the notebooks in numeric order. Notebook 06 is the only one allowed to open the test file. By default (`DRY_RUN = True`) it uses a holdout from the training file and never reads the test file. The real run needs `DRY_RUN = False` and `CONFIRM_FREEZE = True`, and it writes `outputs/metrics.json`, `outputs/final_results.csv` and one `outputs/final_<model>.joblib` per model.

## Team rules

1. The test file is untouched until the final evaluation, which only the leader (Member 1) runs. All choices (imputation, feature selection, tuning) use the training set and cross-validation.
2. Always use a pipeline (`make_pipeline`). Imputers, encoders and scalers are fitted on training folds only, to avoid data leakage.
3. Seed 42 and `StratifiedKFold(5)` everywhere, so results are reproducible and comparable.
4. Import from `src/`; do not copy constants or functions into notebooks.
5. Git workflow: one branch per person, small commits, pull request to main, the leader merges.
6. Every plot has a one-line insight written under it.
