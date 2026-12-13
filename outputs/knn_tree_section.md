# KNN and Decision Tree

Both models were tuned on the training file only (5,613 rows) with `GridSearchCV`, stratified 5-fold cross-validation (seed 42) and macro-F1. Each model sits in the same `make_pipeline()` as the others, so imputation, encoding and scaling are fitted on the training folds only. The analysis is in `notebooks/05_knn_tree.ipynb`; figures are in `figures/` (prefixes `knn_` and `tree_`).

## 1. K-Nearest Neighbours

KNN stores the training rows and classifies a new student by a majority vote among the `k` closest students, using Euclidean distance over the 23 preprocessed columns.

**Scaling.** Because the distance adds up the differences of all columns, a column's influence depends on its unit when the data is not scaled. We tested this by changing only the unit of one column: measuring Sleep_Hours in minutes instead of hours lowered unscaled KNN from 0.768 to 0.726 macro-F1, while scaled KNN stayed at 0.778. Standardization makes the model independent of units, so KNN uses the StandardScaler from the shared pipeline.

**Hyperparameters.** We searched `n_neighbors` from 1 to 50 and `weights` ∈ {uniform, distance} (100 combinations).

| k | weights | Train macro-F1 | CV macro-F1 |
|---|---|---|---|
| 1 | uniform | 1.000 | 0.659 |
| 5 | uniform | 0.838 | 0.727 |
| **14** | **uniform** | **0.826** | **0.778** |
| 25 | uniform | 0.781 | 0.750 |
| 50 | uniform | 0.744 | 0.724 |
| 14 | distance | 1.000 | 0.759 |

- **n_neighbors.** With k = 1 every training student is its own nearest neighbour, so the train score is perfect but the CV score is the lowest (over-fitting). As k grows the gap closes and the CV score peaks at k = 14. Beyond about k = 25 both scores fall, because neighbourhoods include students from other classes (under-fitting). (Figure: `knn_k_weights.png`)
- **weights.** Distance weighting gives every training row an infinite vote for itself, so the train score is always 1.00. Its CV score stays about 0.02 below uniform weighting, so we keep uniform votes.
- The uniform curve zigzags between even and odd k: with an even k a vote can tie, and ties go to the alphabetically first class (High or Low), which offsets KNN's lean towards the large Medium class.
- Side check: Manhattan distance (p = 1) scored 0.719, below Euclidean (0.778).

**Best KNN:** `n_neighbors = 14`, `weights = 'uniform'`, CV macro-F1 = **0.778**. In cross-validated predictions on the training set, Medium recall is 0.94 but Low recall is 0.60: borderline students are usually voted into the majority class.

## 2. Decision Tree

A decision tree splits the data with yes/no questions on one feature at a time. At each node it chooses the feature and threshold that reduce Gini impurity, 1 − Σ pᵢ², the most. The root split is *Attendance ≤ 82.5*, which lowers the weighted Gini from 0.606 to 0.537 and sends 1,160 of the 1,234 Low students to one side and 1,150 of the 1,380 High students to the other. Trees compare each feature with a threshold, so scaling has no effect (0.7208 unscaled vs 0.7212 scaled at depth 8) and the tree runs without it.

**Hyperparameters.** We searched `max_depth` ∈ {1, …, 20, None} and `min_samples_leaf` ∈ {1, 2, 5, 10, 20, 30, 50, 75, 100} (189 combinations).

- **max_depth.** With one split the tree can only predict two classes (CV 0.30). The CV score rises to 0.72 at depth 8–9. Deeper trees reach a train score of 1.00 while the CV score slowly falls, because the extra splits fit individual students (over-fitting). (Figure: `tree_depth_leaf_curves.png`)
- **min_samples_leaf.** At depth 12, leaves of 1 student give train 0.98 vs CV 0.72. Requiring at least 10 students per leaf lowers the train score to 0.84 and raises the CV score to its best, 0.733. Leaves of 50–100 students are too coarse and both scores drop (under-fitting).
- The two interact: once `min_samples_leaf` ≥ 10, depth barely matters beyond about 10, because the leaf rule stops the tree first (Figure: `tree_grid_heatmap.png`).
- Side check: entropy (information gain) scored 0.732, practically equal to Gini (0.733).

**Best tree:** `max_depth = 12`, `min_samples_leaf = 10`, CV macro-F1 = **0.733**.

**Feature importance.** Hours_Studied (0.33) and Attendance (0.33) carry two thirds of the tree's Gini reduction, followed by Previous_Scores (0.10), Access_to_Resources (0.06), Tutoring_Sessions (0.04) and Parental_Involvement (0.04). Gender, School_Type and Commute_Mode contribute almost nothing. This agrees with the single-feature check in the preprocessing section (Attendance 0.56, Hours_Studied 0.45) (Figure: `tree_feature_importance.png`, readable depth-3 tree: `tree_shallow_depth3.png`).

## 3. Summary

| Model | Best hyperparameters | CV macro-F1 |
|---|---|---|
| KNN | n_neighbors = 14, weights = uniform | 0.778 |
| Decision Tree | max_depth = 12, min_samples_leaf = 10 | 0.733 |

Both models make errors almost only between neighbouring classes (Low ↔ Medium, Medium ↔ High), which is expected because the classes are narrow bands of one exam score. Both score well below Logistic Regression (about 0.96). The exam score behaves roughly like a weighted sum of many features, which a linear model represents directly. A tree must approximate this sum with a staircase of axis-aligned splits and over-fits before the staircase is fine enough, and KNN's distance gives the many weak features the same weight as the strong ones.
