# Data Preprocessing

All preprocessing decisions were made on the training file only (5,613 rows) using stratified 5-fold cross-validation (seed 42) and macro-F1. The test file was not used for any decision. Every step that learns something from the data (imputation, encoding, scaling) is placed inside a scikit-learn Pipeline (`make_pipeline()`), so in every fold it is fitted on the training part only. The code is in `src/data_utils.py` (`clean_data()` and `build_preprocessor()`) and the analysis is in `notebooks/01_eda_cleaning.ipynb`.

## 1. Data profiling

The training set has 5,613 rows and 21 columns: 6 numeric features, 14 categorical features and the target. The target is imbalanced (Medium 2,999, High 1,380, Low 1,234), which is why we report macro-F1 and not accuracy.

- **Duplicates:** there are no duplicate rows in the training set, and no row appears in both the training and the testing file.
- **Categories:** every categorical column contains only the values listed in the brief. We found no typos, extra spaces or capitalization differences. `clean_data()` still strips spaces and fixes the case so new data cannot create fake categories.
- **Missing values:** 218 rows (3.9%) have at least one missing value. Most of them are in three columns: Parental_Education_Level (82), Teacher_Quality (69) and Distance_from_Home (57). The other columns are missing only 1 to 3 values each (Figure: `prep_missing_values.png`).

## 2. Invalid values

We checked every numeric column against the range given in the brief. The only invalid entry is **Attendance = -91** (one row). It might be a typo for 91, but there is no way to confirm it, so `clean_data()` replaces any value outside its allowed range with NaN, and the imputer fills it like any other missing value. This rule does not learn anything from the data, so it is applied to both files without leakage, and no rows are removed (the test file keeps all 991 rows).

## 3. Missing values

We compared four options with two models from the course, Logistic Regression and KNN (k = 15):

| Strategy | Logistic Regression | KNN |
|---|---|---|
| Mode (categorical) + median (numeric) | 0.9621 ± 0.0025 | 0.7556 ± 0.0153 |
| 'Missing' as its own category, one-hot | 0.9640 ± 0.0043 | 0.7203 ± 0.0059 |
| Mode + missing-indicator columns for the 3 high-NA columns | 0.9635 ± 0.0039 | 0.7539 ± 0.0130 |
| Mode + mean (numeric) | 0.9625 ± 0.0028 | 0.7558 ± 0.0152 |

For Logistic Regression the differences (at most 0.002) are smaller than the variation between folds, so it cannot separate the strategies. KNN can: the 'Missing' category is clearly worse, because one-hot encoding all 13 categorical columns adds many extra 0/1 columns to the distance (Figure: `prep_missing_strategies.png`). We chose **mode for categorical columns and median for numeric columns**. It is best or equal for both models, it is the simplest, it keeps the order of the ordinal columns (a 'Missing' value has no place between Low and High), and it adds no extra columns. The median and the mean give the same score because the numeric columns miss only 1 to 3 values, but the median is not affected by outliers.

## 4. Outliers

We applied the IQR rule (outlier if below Q1 − 1.5·IQR or above Q3 + 1.5·IQR). Two columns have outliers: Hours_Studied (39 values, outside 4 to 36 hours) and Tutoring_Sessions (366 values, 4 or more sessions per month, since most students take 0 to 2). All of these values are inside the allowed ranges, so they are real students and not errors.

Removing rows is not possible for the test file, so we compared keeping the values with capping them to the IQR limits. Capping lowered macro-F1 from 0.9621 to 0.9575. High study hours are linked to the High class (Figure: `prep_hours_by_class.png`), so capping removes useful information. **We kept the outliers.**

## 5. Encoding

| Type | Columns | Encoding |
|---|---|---|
| Ordinal (8) | Parental_Involvement, Access_to_Resources, Motivation_Level, Family_Income, Teacher_Quality, Peer_Influence, Parental_Education_Level, Distance_from_Home | OrdinalEncoder with the order set by hand (e.g. Low = 0, Medium = 1, High = 2) |
| Binary (5) | Extracurricular_Activities, Internet_Access, School_Type, Learning_Disabilities, Gender | 0 / 1 |
| Nominal (1) | Commute_Mode | One-hot (4 columns) |

This gives 23 input columns. We did not use LabelEncoder because it sorts values alphabetically, so Parental_Education_Level would become College = 0, High School = 1, Postgraduate = 2, which is the wrong order. For Commute_Mode, label encoding would suggest that Car is "greater" than Walk, which has no meaning. One-hot encoding avoids this.

## 6. Scaling

The baseline scaled only the 6 numeric columns. We tested Standardization against Min-Max, scaling all columns against numeric only, and no scaling:

| Scaling | Logistic Regression | KNN (k = 15) |
|---|---|---|
| Standardization, numeric columns only | 0.9621 | 0.7556 |
| Standardization, all columns | 0.9628 | 0.6251 |
| Min-Max, numeric columns only | 0.9435 | 0.4373 |
| No scaling | 0.9640 | 0.7631 |

For Logistic Regression, Standardization and no scaling score about the same, but without scaling the solver did not converge even after 5,000 iterations. Min-Max is clearly worse: the numeric features are squeezed into 0 to 1, so the model needs larger weights for them, and the default regularization (C = 1) penalizes large weights.

KNN is much more sensitive, because a column's weight in the distance depends on the size of its values. With Standardization on the numeric columns, Attendance and Hours_Studied (the two strongest features) still spread over roughly −2 to +2 and lead the distance. With Min-Max they shrink to 0 to 1, and when every column is standardized the 17 weak categorical columns count as much as the strong ones, so the distance becomes mostly noise (Figure: `prep_scaling.png`). **We chose StandardScaler on the numeric columns only.** KNN should also benefit from feature selection.

## 7. Data leakage check

The baseline macro-F1 of about 0.96 is high, so we checked for leakage in three ways:

1. No rows are shared between the training and testing files.
2. No single feature can predict the class alone. The best single feature is Attendance (macro-F1 0.56), then Hours_Studied (0.45). All other features alone score about 0.23 (Figure: `prep_single_feature.png`). The high score comes from combining features, not from one leaking column.
3. Fitting the preprocessing on all the training data before cross-validation (the wrong way) gives 0.9627, almost the same as the correct Pipeline (0.9621). The score is therefore not caused by leakage. We still keep everything inside the Pipeline, because later steps such as feature selection and resampling could leak much more.

## 8. Summary of choices

| Step | Choice |
|---|---|
| Invalid values | Out-of-range values set to NaN (1 value) |
| Missing values | Most frequent value (categorical), median (numeric), inside the Pipeline |
| Outliers | Kept (capping reduced macro-F1) |
| Encoding | Ordinal (8), binary (5), one-hot Commute_Mode (4) → 23 columns |
| Scaling | StandardScaler on the numeric columns only |
| Leakage | None found |
