"""Loading, cleaning and the preprocessing pipeline.

Member 2 version: clean_data() and build_preprocessor() improved, names and old
arguments unchanged, so code written for the baseline still works.
Every choice here is tested in notebooks/01_eda_cleaning.ipynb.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config as C

# allowed values of the nominal column (config only lists the column name)
NOMINAL_VALUES = {"Commute_Mode": ["Walk", "Bicycle", "Bus", "Car"]}

# the 3 columns that hold most of the missing values (used by cat_missing="indicator")
HIGH_NA_COLS = ["Teacher_Quality", "Parental_Education_Level", "Distance_from_Home"]


def load_raw(path):
    """Read a CSV; 'NA' strings become NaN."""
    return pd.read_csv(path, na_values=["NA"])


def clean_data(df):
    """Stateless cleaning (safe to apply to train AND test).

    Nothing is learned from the data here and no rows are dropped (the test file keeps
    all its rows). Missing / invalid values become NaN and the imputer in the Pipeline fills them.
      1. numeric columns: force numbers, values outside the brief's range -> NaN
         (train has one: Attendance = -91; we can't know the real value, so we don't guess)
      2. categorical columns: strip spaces and fix capitalization ("high " -> "High"),
         anything not in the allowed list -> NaN
      3. target: same text fix; rows with a missing target are removed later by split_xy()
    Outliers are kept on purpose: capping them lowered CV macro-F1 (see notebook, section 4).
    """
    df = df.copy()

    # 1) numeric
    for col, (lo, hi) in C.VALID_RANGES.items():
        df[col] = pd.to_numeric(df[col], errors="coerce")
        bad = (df[col] < lo) | (df[col] > hi)
        df.loc[bad, col] = np.nan

    # 2) categorical: map the lower-case text back to the official spelling
    allowed = {**C.ORDINAL, **{c: list(v) for c, v in C.BINARY.items()}, **NOMINAL_VALUES}
    for col, values in allowed.items():
        lookup = {v.lower(): v for v in values}
        df[col] = df[col].map(lambda v: lookup.get(v.strip().lower(), np.nan) if isinstance(v, str) else np.nan)
        df[col] = df[col].astype("object")

    # 3) target
    if C.TARGET in df.columns:
        lookup = {v.lower(): v for v in C.TARGET_ORDER}
        df[C.TARGET] = df[C.TARGET].map(
            lambda v: lookup.get(v.strip().lower(), np.nan) if isinstance(v, str) else np.nan
        ).astype("object")

    return df


def split_xy(df):
    """Return X (features) and y (target). Drops rows with no target."""
    df = df.dropna(subset=[C.TARGET])
    return df.drop(columns=[C.TARGET]), df[C.TARGET]


def _scaler(scale, scaler):
    if not scale or scaler is None:
        return []
    if scaler == "standard":
        return [("scale", StandardScaler())]
    if scaler == "minmax":
        return [("scale", MinMaxScaler())]
    raise ValueError("scaler must be 'standard', 'minmax' or None")


def build_preprocessor(scale=True, scaler="standard", cat_missing="mode", num_impute="median",
                       scale_all=False):
    """ColumnTransformer: impute + encode + (optionally) scale.
    ALWAYS put this inside a Pipeline with the model so it is fitted on training folds only
    (no data leakage). Defaults = the choices made in 01_eda_cleaning.ipynb.

    scale       : False -> no scaling at all (same as the baseline argument; fine for trees)
    scaler      : "standard" (default, best in CV) or "minmax"
    cat_missing : "mode"      -> most frequent value (default)
                  "category"  -> 'Missing' becomes its own value, all categoricals one-hot
                  "indicator" -> mode + a 0/1 "was missing" column for the 3 high-NA columns
    num_impute  : "median" (default) or "mean"
    scale_all   : False (default) -> scale only the 6 numeric columns, like the baseline
                  True            -> also scale the encoded categorical columns
                  (tested: scaling everything drops KNN from about 0.76 to 0.63, LogReg unchanged)
    """
    sc = _scaler(scale, scaler)
    cat_sc = sc if scale_all else []
    numeric = Pipeline([("imp", SimpleImputer(strategy=num_impute))] + sc)

    ord_cols = list(C.ORDINAL)
    bin_cols = list(C.BINARY)

    if cat_missing == "category":
        cat = Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ] + cat_sc)
        return ColumnTransformer([
            ("num", numeric, C.NUMERIC),
            ("cat", cat, ord_cols + bin_cols + C.NOMINAL),
        ])

    if cat_missing not in ("mode", "indicator"):
        raise ValueError("cat_missing must be 'mode', 'category' or 'indicator'")

    ordinal = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("enc", OrdinalEncoder(categories=[C.ORDINAL[c] for c in ord_cols])),
    ] + cat_sc)
    binary = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("enc", OrdinalEncoder(categories=[list(C.BINARY[c]) for c in bin_cols])),
    ] + cat_sc)
    nominal = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ] + cat_sc)
    parts = [
        ("num", numeric, C.NUMERIC),
        ("ord", ordinal, ord_cols),
        ("bin", binary, bin_cols),
        ("nom", nominal, C.NOMINAL),
    ]
    if cat_missing == "indicator":
        parts.append(("was_missing", MissingIndicator(features="all"), HIGH_NA_COLS))
    return ColumnTransformer(parts)


def make_pipeline(model, scale=True, **prep_options):
    """preprocessing + model in one object. Use this for CV, GridSearchCV and final fit.
    Extra options go to build_preprocessor, e.g. make_pipeline(knn, scaler="minmax")."""
    return Pipeline([("prep", build_preprocessor(scale=scale, **prep_options)), ("model", model)])
