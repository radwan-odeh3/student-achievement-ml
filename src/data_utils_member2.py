# ---------------------------------------------------------------
# Member 2 - data cleaning and preprocessing
# Paste the constants and the two functions below into src/data_utils.py
# (replace the old clean_data() and build_preprocessor(), same names).
# ---------------------------------------------------------------
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler, MinMaxScaler

TARGET = "Achievement_Level"

NUMERIC_COLS = ["Hours_Studied", "Attendance", "Sleep_Hours", "Previous_Scores",
                "Tutoring_Sessions", "Physical_Activity"]

# allowed ranges from the project brief
VALID_RANGES = {
    "Hours_Studied": (0, 44),
    "Attendance": (0, 100),
    "Sleep_Hours": (4, 10),
    "Previous_Scores": (50, 100),
    "Tutoring_Sessions": (0, 8),
    "Physical_Activity": (0, 6),
}

# ordinal columns with their order (low -> high)
ORDINAL_COLS = {
    "Parental_Involvement": ["Low", "Medium", "High"],
    "Access_to_Resources": ["Low", "Medium", "High"],
    "Motivation_Level": ["Low", "Medium", "High"],
    "Family_Income": ["Low", "Medium", "High"],
    "Teacher_Quality": ["Low", "Medium", "High"],
    "Peer_Influence": ["Negative", "Neutral", "Positive"],
    "Parental_Education_Level": ["High School", "College", "Postgraduate"],
    "Distance_from_Home": ["Near", "Moderate", "Far"],
}

# binary columns -> 0 / 1 (first value becomes 0)
BINARY_COLS = {
    "Extracurricular_Activities": ["No", "Yes"],
    "Internet_Access": ["No", "Yes"],
    "School_Type": ["Public", "Private"],
    "Learning_Disabilities": ["No", "Yes"],
    "Gender": ["Male", "Female"],
}

# no order between the values, so one-hot
NOMINAL_COLS = ["Commute_Mode"]

# the 3 columns that have most of the missing values
HIGH_NA_COLS = ["Teacher_Quality", "Parental_Education_Level", "Distance_from_Home"]


def clean_data(df):
    """Fix invalid entries row by row. No statistics are learned here,
    so it is safe to call on train and test (imputing is done later in the Pipeline).
    Rows are never dropped, so the test file keeps all 991 rows."""
    df = df.copy()

    # 1) text columns: remove extra spaces and fix capitalization ("high " -> "High")
    allowed = {**ORDINAL_COLS, **BINARY_COLS, "Commute_Mode": ["Walk", "Bicycle", "Bus", "Car"]}
    for col, values in allowed.items():
        if col not in df.columns:
            continue
        lookup = {v.lower(): v for v in values}
        s = df[col].astype("string").str.strip().str.lower()
        df[col] = s.map(lookup)          # anything not in the allowed list -> NaN
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)

    # 2) numeric columns: force numbers, values outside the brief's range -> NaN
    #    (e.g. Attendance = -91: we can't know the real value, so the imputer fills it)
    for col, (low, high) in VALID_RANGES.items():
        if col not in df.columns:
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[(df[col] < low) | (df[col] > high), col] = np.nan

    # 3) rows without a valid target can't be used for training
    if TARGET in df.columns:
        df[TARGET] = df[TARGET].astype("string").str.strip().str.title()
        df = df[df[TARGET].isin(["Low", "Medium", "High"])]
        df[TARGET] = df[TARGET].astype(object)

    return df.reset_index(drop=True)


def build_preprocessor(scaler="standard", cat_missing="mode", num_impute="median"):
    """Impute + encode + scale. Returned unfitted, so it must go inside a Pipeline.

    scaler      : "standard" (default), "minmax" or None
    cat_missing : "mode"      -> fill with most frequent value (default, chosen by CV)
                  "category"  -> 'Missing' becomes its own value, all categoricals one-hot
                  "indicator" -> mode + an extra 0/1 column saying the value was missing
    num_impute  : "median" (default) or "mean"
    """
    ordinal_cols = list(ORDINAL_COLS)
    binary_cols = list(BINARY_COLS)

    num_pipe = Pipeline([("impute", SimpleImputer(strategy=num_impute))])

    if cat_missing == "category":
        cat_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        steps = [("num", num_pipe, NUMERIC_COLS),
                 ("cat", cat_pipe, ordinal_cols + binary_cols + NOMINAL_COLS)]
    else:
        ord_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ordinal", OrdinalEncoder(categories=list(ORDINAL_COLS.values()))),
        ])
        bin_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("binary", OrdinalEncoder(categories=list(BINARY_COLS.values()))),
        ])
        nom_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        steps = [("num", num_pipe, NUMERIC_COLS),
                 ("ord", ord_pipe, ordinal_cols),
                 ("bin", bin_pipe, binary_cols),
                 ("nom", nom_pipe, NOMINAL_COLS)]
        if cat_missing == "indicator":
            steps.append(("was_missing", MissingIndicator(features="all"), HIGH_NA_COLS))

    encoder = ColumnTransformer(steps, remainder="drop", verbose_feature_names_out=False)

    if scaler == "standard":
        return Pipeline([("encode", encoder), ("scale", StandardScaler())])
    if scaler == "minmax":
        return Pipeline([("encode", encoder), ("scale", MinMaxScaler())])
    return Pipeline([("encode", encoder)])
