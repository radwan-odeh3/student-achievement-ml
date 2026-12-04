"""Smoke test + template. Run from the project root:  python -m notebooks.baseline_demo
Shows the intended pattern: clean -> split -> pipeline -> CV on TRAIN only. (Test set NOT touched.)"""
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src import config as C
from src.data_utils import clean_data, load_raw, make_pipeline, split_xy

train = clean_data(load_raw(C.TRAIN_PATH))
X, y = split_xy(train)
print("train shape:", X.shape)

pipe = make_pipeline(LogisticRegression(max_iter=2000))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=C.RANDOM_STATE)
scores = cross_val_score(pipe, X, y, cv=cv, scoring="f1_macro")
print("5-fold CV macro-F1: %.3f +/- %.3f" % (scores.mean(), scores.std()))
