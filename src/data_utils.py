"""Loading, cleaning and the BASELINE preprocessing pipeline.

The baseline lets everybody start modeling on day 1.
The Preprocessing owner (Member 2) will later improve clean_data() / build_preprocessor()
and push a better version - everyone then just pulls; the function names stay the same.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config as C


def load_raw(path):
    """Read a CSV; 'NA' strings become NaN."""
    return pd.read_csv(path, na_values=["NA"])


def clean_data(df):
    """Stateless cleaning (safe to apply to train AND test).
    Baseline: invalid numeric values (outside brief ranges) -> NaN so the imputer handles them.
    Member 2: extend this (strip spaces, fix typos, review every column, outlier policy...).
    """
    df = df.copy()
    for col, (lo, hi) in C.VALID_RANGES.items():
        bad = (df[col] < lo) | (df[col] > hi)
        df.loc[bad, col] = np.nan
    cat_cols = list(C.ORDINAL) + list(C.BINARY) + C.NOMINAL
    for col in cat_cols:
        df[col] = df[col].astype("object").where(df[col].notna(), np.nan)
        df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)
    # any value not in the allowed categories -> NaN
    for col, cats in C.ORDINAL.items():
        df.loc[~df[col].isin(cats), col] = np.nan
    for col, (a, b) in C.BINARY.items():
        df.loc[~df[col].isin([a, b]), col] = np.nan
    return df


def split_xy(df):
    """Return X (features) and y (target). Drops rows with no target."""
    df = df.dropna(subset=[C.TARGET])
    return df.drop(columns=[C.TARGET]), df[C.TARGET]


def build_preprocessor(scale=True):
    """ColumnTransformer: impute + encode + (optionally) scale.
    ALWAYS put this inside a Pipeline with the model so it is fitted on training folds only
    (no data leakage). Use scale=False for tree-based models if you like.
    """
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))

    ord_cols = list(C.ORDINAL)
    ordinal = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("enc", OrdinalEncoder(categories=[C.ORDINAL[c] for c in ord_cols])),
    ])
    bin_cols = list(C.BINARY)
    binary = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("enc", OrdinalEncoder(categories=[list(C.BINARY[c]) for c in bin_cols])),
    ])
    nominal = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), C.NUMERIC),
        ("ord", ordinal, ord_cols),
        ("bin", binary, bin_cols),
        ("nom", nominal, C.NOMINAL),
    ])


def make_pipeline(model, scale=True):
    """preprocessing + model in one object. Use this for CV, GridSearchCV and final fit."""
    return Pipeline([("prep", build_preprocessor(scale=scale)), ("model", model)])
