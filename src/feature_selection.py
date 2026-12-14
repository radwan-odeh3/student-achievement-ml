
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.feature_selection import RFE
from sklearn.feature_selection import SelectFromModel
from collections import Counter
from sklearn.inspection import permutation_importance

from src import config as C
from src.data_utils import (
    load_raw,
    clean_data,
    split_xy,
    build_preprocessor
)


class CorrelationFilter(BaseEstimator, TransformerMixin):

    def __init__(self, threshold=0.90):
        self.threshold = threshold

    def fit(self, X, y=None):

        X = np.asarray(X, dtype=float)

        self.n_features_in_ = X.shape[1]

        corr_matrix = pd.DataFrame(X).corr().abs()

        upper_triangle = corr_matrix.where(
            np.triu(
                np.ones(corr_matrix.shape),
                k=1
            ).astype(bool)
        )

        self.support_ = np.ones(
            self.n_features_in_,
            dtype=bool
        )

        for column in upper_triangle.columns:

            if (upper_triangle[column] > self.threshold).any():
                self.support_[column] = False

        return self

    def transform(self, X):

        X = np.asarray(X, dtype=float)

        return X[:, self.support_]

    def get_support(self):

        return self.support_.copy()

    def get_feature_names_out(self, input_features=None):

        if input_features is None:
            input_features = [
                f"x{i}" for i in range(self.n_features_in_)
            ]

        return np.asarray(input_features)[self.support_]


def run_correlation_filter():

    # Load and clean training data
    train = clean_data(load_raw(C.TRAIN_PATH))

    X, y = split_xy(train)

    # Build preprocessing + correlation filter + model
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("correlation_filter", CorrelationFilter(threshold=0.90)),
        ("model", LogisticRegression(max_iter=2000))
    ])

    # Stratified 5-fold cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=C.RANDOM_STATE
    )

    scores = cross_val_score(
        pipeline,
        X,
        y,
        cv=cv,
        scoring="f1_macro"
    )

    print("\n===== CORRELATION FILTER RESULTS =====")

    print(
        "5-fold CV Macro-F1: %.3f +/- %.3f"
        % (scores.mean(), scores.std())
    )

    # Fit preprocessing and filter on all training data
    # only to inspect the selected feature names.
    selection_pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("correlation_filter", CorrelationFilter(threshold=0.90))
    ])

    selection_pipeline.fit(X, y)

    preprocessor = selection_pipeline.named_steps["preprocessor"]
    selector = selection_pipeline.named_steps["correlation_filter"]

    all_features = preprocessor.get_feature_names_out()

    selected_features = selector.get_feature_names_out(all_features)

    removed_features = [
        name
        for name, keep in zip(all_features, selector.get_support())
        if not keep
    ]

    print("\nOriginal transformed features:", len(all_features))
    print("Selected features:", len(selected_features))
    print("Removed features:", len(removed_features))

    print("\nSelected features:")
    for feature in selected_features:
        print("-", feature)

    print("\nRemoved features:")
    for feature in removed_features:
        print("-", feature)

def mixed_mutual_info_score(X, y):

    # First 6 columns are numerical.
    # All remaining encoded columns are categorical.
    discrete_mask = np.zeros(X.shape[1], dtype=bool)
    discrete_mask[len(C.NUMERIC):] = True

    return mutual_info_classif(
        X,
        y,
        discrete_features=discrete_mask,
        random_state=C.RANDOM_STATE
    )


def run_mutual_information():

    train = clean_data(load_raw(C.TRAIN_PATH))
    X, y = split_xy(train)

    # Get feature names and MI scores for reporting.
    preprocessor = build_preprocessor()
    X_prepared = preprocessor.fit_transform(X, y)

    feature_names = preprocessor.get_feature_names_out()

    mi_scores = mixed_mutual_info_score(X_prepared, y)

    ranking = pd.DataFrame({
        "Feature": feature_names,
        "Mutual_Information": mi_scores
    }).sort_values(
        by="Mutual_Information",
        ascending=False
    )

    # Save Mutual Information ranking
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)

    ranking.to_csv(
        C.OUT_DIR / "mutual_information_ranking.csv",
        index=False
    )

    print("MI ranking saved successfully.")

    print("\n===== MUTUAL INFORMATION RANKING =====")
    print(ranking.to_string(index=False))

    # Test different numbers of selected features.
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=C.RANDOM_STATE
    )

    k_values = [5, 10, 15, 20, 23]
    results = {}

    print("\n===== MUTUAL INFORMATION CV RESULTS =====")

    for k in k_values:

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("selector", SelectKBest(
                score_func=mixed_mutual_info_score,
                k=k
            )),
            ("model", LogisticRegression(max_iter=2000))
        ])

        scores = cross_val_score(
            pipeline,
            X,
            y,
            cv=cv,
            scoring="f1_macro"
        )

        results[k] = scores.mean()

        print(
            f"Top {k} features: "
            f"{scores.mean():.3f} +/- {scores.std():.3f}"
        )

    # Choose the best candidate for further inspection.
    best_k = max(results, key=lambda k: (results[k], -k))

    selector = SelectKBest(
        score_func=mixed_mutual_info_score,
        k=best_k
    )

    selector.fit(X_prepared, y)

    selected_features = feature_names[selector.get_support()]

    print("\nBest candidate number of features:", best_k)

    print("\nSelected features:")
    for feature in selected_features:
        print("-", feature)

def run_rfe():

    train = clean_data(load_raw(C.TRAIN_PATH))
    X, y = split_xy(train)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=C.RANDOM_STATE
    )

    k_values = [5, 10, 15, 20, 23]
    results = {}

    print("\n===== RFE CV RESULTS =====")

    for k in k_values:

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),

            ("selector", RFE(
                estimator=LogisticRegression(max_iter=2000),
                n_features_to_select=k,
                step=1
            )),

            ("model", LogisticRegression(max_iter=2000))
        ])

        scores = cross_val_score(
            pipeline,
            X,
            y,
            cv=cv,
            scoring="f1_macro"
        )

        results[k] = scores.mean()

        print(
            f"Top {k} features: "
            f"{scores.mean():.3f} +/- {scores.std():.3f}"
        )

    best_k = max(results, key=lambda k: (results[k], -k))

    # Fit the selector on all training data for reporting
    preprocessor = build_preprocessor()
    X_prepared = preprocessor.fit_transform(X, y)

    feature_names = preprocessor.get_feature_names_out()

    selector = RFE(
        estimator=LogisticRegression(max_iter=2000),
        n_features_to_select=best_k,
        step=1
    )

    selector.fit(X_prepared, y)

    ranking = pd.DataFrame({
        "Feature": feature_names,
        "RFE_Rank": selector.ranking_,
        "Selected": selector.support_
    }).sort_values(
        by=["RFE_Rank", "Feature"]
    )

    print("\nBest candidate number of features:", best_k)

    print("\nRFE Feature Ranking:")
    print(ranking.to_string(index=False))

    C.OUT_DIR.mkdir(parents=True, exist_ok=True)

    ranking.to_csv(
        C.OUT_DIR / "rfe_feature_ranking.csv",
        index=False
    )

    print("\nRanking saved to outputs/rfe_feature_ranking.csv")

def run_l1_selection():

    train = clean_data(load_raw(C.TRAIN_PATH))
    X, y = split_xy(train)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=C.RANDOM_STATE
    )

    c_values = [0.01, 0.1, 1.0, 10.0]
    results = {}

    print("\n===== L1 REGULARIZATION CV RESULTS =====")

    for c_value in c_values:

        selector = SelectFromModel(
            estimator=LogisticRegression(
                l1_ratio=1.0,
                solver="saga",
                alpha=1.0 / c_value,
                max_iter=10000,
                random_state=C.RANDOM_STATE
            ),
            threshold="mean"
        )

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("selector", selector),
            ("model", LogisticRegression(max_iter=2000))
        ])

        scores = cross_val_score(
            pipeline,
            X,
            y,
            cv=cv,
            scoring="f1_macro"
        )

        results[c_value] = scores.mean()

        print(
            f"C={c_value}: "
            f"{scores.mean():.3f} +/- {scores.std():.3f}"
        )

    best_c = max(results, key=results.get)

    print("\nBest C value:", best_c)

    # Fit on all training data for feature inspection only
    preprocessor = build_preprocessor()
    X_prepared = preprocessor.fit_transform(X, y)

    feature_names = preprocessor.get_feature_names_out()

    final_selector = SelectFromModel(
        estimator=LogisticRegression(
            l1_ratio=1.0,
            solver="saga",
            alpha=1.0 / best_c,
            max_iter=10000,
            random_state=C.RANDOM_STATE
        ),
        threshold="mean"
    )

    final_selector.fit(X_prepared, y)

    importance = np.abs(
        final_selector.estimator_.coef_
    ).sum(axis=0)

    ranking = pd.DataFrame({
        "Feature": feature_names,
        "L1_Importance": importance,
        "Selected": final_selector.get_support()
    }).sort_values(
        by=["Selected", "L1_Importance"],
        ascending=[False, False]
    )

    print("\n===== L1 FEATURE RANKING =====")
    print(ranking.to_string(index=False))

    print(
        "\nSelected features:",
        final_selector.get_support().sum()
    )

    C.OUT_DIR.mkdir(parents=True, exist_ok=True)

    ranking.to_csv(
        C.OUT_DIR / "l1_feature_ranking.csv",
        index=False
    )

    print("\nRanking saved to outputs/l1_feature_ranking.csv")

def run_selection_stability():

    train = clean_data(load_raw(C.TRAIN_PATH))
    X, y = split_xy(train)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=C.RANDOM_STATE
    )

    counts = {
        "MI": Counter(),
        "RFE": Counter(),
        "L1": Counter()
    }

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y), start=1
    ):

        print(f"\nProcessing Fold {fold}/5")

        X_fold = X.iloc[train_idx]
        y_fold = y.iloc[train_idx]

        # Fit preprocessing only on this training fold
        preprocessor = build_preprocessor()
        X_prepared = preprocessor.fit_transform(
            X_fold, y_fold
        )

        feature_names = preprocessor.get_feature_names_out()

        # Method 1: Mutual Information - Top 20
        mi_selector = SelectKBest(
            score_func=mixed_mutual_info_score,
            k=20
        )
        mi_selector.fit(X_prepared, y_fold)

        # Method 2: RFE - Top 20
        rfe_selector = RFE(
            estimator=LogisticRegression(max_iter=2000),
            n_features_to_select=20,
            step=1
        )
        rfe_selector.fit(X_prepared, y_fold)

        # Method 3: L1 - same setting as previous experiment
        l1_selector = SelectFromModel(
            estimator=LogisticRegression(
                l1_ratio=1.0,
                solver="saga",
                alpha=10.0,
                max_iter=10000,
                random_state=C.RANDOM_STATE
            ),
            threshold="mean"
        )
        l1_selector.fit(X_prepared, y_fold)

        selectors = {
            "MI": mi_selector,
            "RFE": rfe_selector,
            "L1": l1_selector
        }

        for method, selector in selectors.items():

            selected = feature_names[selector.get_support()]

            counts[method].update(selected.tolist())

    # Build stability report
    all_features = sorted(
        set().union(*[
            set(counter.keys())
            for counter in counts.values()
        ])
    )

    rows = []

    for feature in all_features:

        rows.append({
            "Feature": feature,
            "MI_Selected_Folds": counts["MI"][feature],
            "MI_Stability_Percent": counts["MI"][feature] * 20,
            "RFE_Selected_Folds": counts["RFE"][feature],
            "RFE_Stability_Percent": counts["RFE"][feature] * 20,
            "L1_Selected_Folds": counts["L1"][feature],
            "L1_Stability_Percent": counts["L1"][feature] * 20
        })

    stability_df = pd.DataFrame(rows)

    stability_df = stability_df.sort_values(
        by=[
            "MI_Selected_Folds",
            "RFE_Selected_Folds",
            "L1_Selected_Folds"
        ],
        ascending=False
    )

    print("\n===== FEATURE SELECTION STABILITY =====")
    print(stability_df.to_string(index=False))

    C.OUT_DIR.mkdir(parents=True, exist_ok=True)

    stability_df.to_csv(
        C.OUT_DIR / "feature_selection_stability.csv",
        index=False
    )

    print(
        "\nSaved to outputs/feature_selection_stability.csv"
    )

def run_permutation_importance():

    train = clean_data(load_raw(C.TRAIN_PATH))
    X, y = split_xy(train)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=C.RANDOM_STATE
    )

    fold_importances = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y), start=1
    ):

        print(f"\nProcessing Permutation Fold {fold}/5")

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        # Build the baseline model pipeline
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", LogisticRegression(max_iter=2000))
        ])

        # Train only on the training fold
        pipeline.fit(X_train, y_train)

        # Measure importance on the validation fold
        result = permutation_importance(
            pipeline,
            X_val,
            y_val,
            scoring="f1_macro",
            n_repeats=10,
            random_state=C.RANDOM_STATE,
            n_jobs=1
        )

        fold_importances.append(result.importances_mean)

        print(f"Fold {fold} completed.")

    # Combine the results from the five folds
    importance_array = np.vstack(fold_importances)

    importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Permutation_Importance_Mean":
            importance_array.mean(axis=0),

        "Fold_Std":
            importance_array.std(axis=0, ddof=1)
    })

    importance_df = importance_df.sort_values(
        by="Permutation_Importance_Mean",
        ascending=False
    )

    print("\n===== PERMUTATION FEATURE IMPORTANCE =====")

    print(importance_df.to_string(index=False))

    # Save CSV results
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)

    importance_df.to_csv(
        C.OUT_DIR / "permutation_importance.csv",
        index=False
    )

    # Plot feature importance
    plot_df = importance_df.sort_values(
        by="Permutation_Importance_Mean",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.barh(
        plot_df["Feature"],
        plot_df["Permutation_Importance_Mean"],
        xerr=plot_df["Fold_Std"],
        capsize=3
    )

    ax.axvline(0, color="black", linewidth=0.8)

    ax.set_title("Permutation Feature Importance")
    ax.set_xlabel("Decrease in Validation Macro-F1")
    ax.set_ylabel("Feature")

    plt.tight_layout()

    C.FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        C.FIG_DIR / "permutation_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nResults saved:")
    print("- outputs/permutation_importance.csv")
    print("- figures/permutation_importance.png")


if __name__ == "__main__":
    run_permutation_importance()
