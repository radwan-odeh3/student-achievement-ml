# Student Achievement Prediction: Report

**Team:** The Neural Five  
**Project:** Achievement Project  
**Task:** predict `Achievement_Level` (Low / Medium / High) from 20 student features. Metric: macro-F1.  
**Python version:** 3.15.2. Pinned library versions are in `requirements.txt` (scikit-learn 1.10.0, pandas 3.1.2, numpy 2.5.5).  
**Seed:** 42 everywhere. **Cross-validation:** stratified 5-fold, shuffled.

| Member | Part |
|---|---|
| Member 1 (leader) | Class-imbalance study, Random Forest, final evaluation |
| Member 2 | Data cleaning and preprocessing |
| Member 3 | Visualization and feature selection |
| Member 4 | Logistic Regression and SVM, ordinal bonus |
| Member 5 | KNN and Decision Tree |

---

## 1. Data and protocol

- Training file: 5,613 rows, 6 numeric and 14 categorical features, plus the target. Test file: 991 rows.
- Classes in the training file: Medium 2,999 (53.4%), High 1,380 (24.6%), Low 1,234 (22.0%). Because of this imbalance we report macro-F1 and not accuracy alone.
- **The test file was not used for any decision.** Every choice (cleaning, features, hyperparameters, models) was made on the training file with cross-validation. The test file was opened once, by `notebooks/06_final_evaluation.ipynb`, after all parameters were frozen. Nothing was changed after seeing the test results.
- All preprocessing sits inside one scikit-learn `Pipeline` (`make_pipeline()` in `src/data_utils.py`), so imputing, encoding and scaling are fitted on the training part of each fold only.

## 2. Preprocessing (Member 2)

Full details: `outputs/preprocessing_section.md`.

| Step | Choice | Evidence |
|---|---|---|
| Invalid values | Out-of-range values set to missing (one row: Attendance = -91) | Brief ranges |
| Missing values | Mode (categorical), median (numeric) | Equal or best for Logistic Regression and KNN (`figures/prep_missing_strategies.png`) |
| Outliers | Kept | Capping lowered macro-F1 from 0.9621 to 0.9575 (`figures/prep_outliers_boxplots.png`) |
| Encoding | 8 ordinal columns in hand-set order, 5 binary, Commute_Mode one-hot: 23 columns | Alphabetical label encoding would give a wrong order |
| Scaling | StandardScaler on the 6 numeric columns | KNN drops to 0.44 with Min-Max (`figures/prep_scaling.png`) |

**Leakage check.** The baseline score of about 0.96 is high, so we checked it. There are no shared rows between the two files. No single feature predicts the class alone (best: Attendance, 0.56). Fitting the preprocessing outside the pipeline changed the score by only 0.0006. We found no evidence that the score comes from leakage.

## 3. Exploration and feature selection (Member 3)

Full details: `outputs/member3_report.md`. Figures: `figures/class_distribution.png`, `figures/numeric_histograms_by_class.png`, `figures/numeric_boxplots_by_class.png`, `figures/categorical_*.png`, `figures/correlation_heatmap.png`, `figures/attendance_vs_hours.png`, `figures/permutation_importance.png`.

- Attendance and Hours_Studied are the strongest features in every analysis: mutual information, RFE, L1 stability and permutation importance.
- Correlations between the numeric features are very small (none larger than 0.03 in size).
- Feature selection did not help. Keeping all 23 columns (0.962) is as good as RFE with 20 (0.963, a difference within noise). Smaller sets lose accuracy (RFE 15: 0.947, 10: 0.865; L1 with 8 features: 0.848). **All models therefore use all 23 columns.**

## 4. Models and tuning (training data only)

Every model was tuned with cross-validated search on the training file.

| Model | Owner | Tuned settings | Best setting | CV macro-F1 |
|---|---|---|---|---|
| Logistic Regression | Member 4 | C, penalty | L1, C = 10, saga solver | 0.9648 ± 0.0038 |
| SVM | Member 4 | kernel, C, gamma, degree | linear kernel, C = 100 | 0.9683 ± 0.0048 |
| KNN | Member 5 | k (1 to 50), weights | k = 14, uniform | 0.7778 ± 0.0139 |
| Decision Tree | Member 5 | max_depth, min_samples_leaf | depth 12, leaf 10 | 0.7330 ± 0.0126 |
| Random Forest (bonus) | Member 1 | n_estimators, max_depth | 100 trees, no depth limit | 0.8130 ± 0.0118 |

Figures: `figures/m4_logreg_c_curve.png`, `figures/m4_svm_tuning_heatmap.png`, `figures/knn_k_weights.png`, `figures/tree_depth_leaf_curves.png`, `figures/tree_grid_heatmap.png`, `figures/enh_random_forest_hyperparams.png`.

Observations on tuning:

- **Logistic Regression.** Strong regularization (C below 0.05) under-fits. C = 10 with L1 was best.
- **SVM.** The linear kernel won. The best C (100) is the largest value in the grid, so a larger C might score slightly higher. We did not test this.
- **KNN.** k = 1 over-fits (train 1.00, CV 0.66). Distance weighting also scored lower in CV (0.759 vs 0.778). Scaling matters: without it the result changes with the unit of a column.
- **Decision Tree.** Deeper trees reach a train score of 1.00 while CV falls, so a minimum leaf size of 10 was needed.
- **Random Forest.** Depth matters a lot (0.33 at depth 3, about 0.81 from depth 20). The number of trees makes almost no difference (within 0.004).

### Enhancements

- **Class imbalance** (Logistic Regression, `figures/enh_imbalance_recall.png`):

| Setup | Macro-F1 | Recall Low | Recall Medium | Recall High |
|---|---|---|---|---|
| Baseline | 0.962 | 0.944 | 0.980 | 0.948 |
| class_weight = balanced | 0.944 | 0.991 | 0.913 | 0.974 |
| SMOTE | 0.953 | 0.982 | 0.932 | 0.975 |

  Balancing raises the recall of Low and High but lowers Medium recall and macro-F1. The imbalance is mild, so we kept the original data. `class_weight="balanced"` also lowered macro-F1 for both Logistic Regression (0.9648 to 0.9476) and SVM (0.9683 to 0.9540).
- **Ordinal logistic regression** (Member 4): two binary models ("at least Medium", "High") gave the same macro-F1 (0.9648) and the same predictions as the standard model. Respecting the class order adds nothing here.

## 5. Final results on the test file

One evaluation, after the freeze. The models were refitted on all 5,613 training rows. Source: `outputs/final_results.csv` and `outputs/metrics.json`.

| Model | Accuracy | Precision (macro) | Recall (macro) | **Macro-F1** | CV macro-F1 | Gap (CV − test) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.971 | 0.973 | 0.965 | **0.969** | 0.965 | -0.004 |
| SVM | 0.969 | 0.968 | 0.966 | **0.967** | 0.968 | +0.001 |
| Random Forest | 0.837 | 0.882 | 0.783 | **0.818** | 0.813 | -0.005 |
| Decision Tree | 0.762 | 0.752 | 0.756 | **0.754** | 0.733 | -0.021 |
| KNN | 0.780 | 0.827 | 0.717 | **0.753** | 0.778 | +0.025 |

Figure: `figures/final_model_comparison.png`.

Per-class recall on the test file:

| Model | Low | Medium | High |
|---|---|---|---|
| Logistic Regression | 0.950 | 0.983 | 0.963 |
| SVM | 0.959 | 0.975 | 0.963 |
| Random Forest | 0.670 | 0.958 | 0.721 |
| Decision Tree | 0.716 | 0.773 | 0.779 |
| KNN | 0.596 | 0.924 | 0.631 |

Confusion matrices: `figures/cm_Logistic_Regression.png`, `figures/cm_SVM.png`, `figures/cm_KNN.png`, `figures/cm_Decision_Tree.png`, `figures/cm_Random_Forest.png`.

## 6. Observations and conclusions

1. **Linear models win by a wide margin.** Logistic Regression (0.969) and SVM with a linear kernel (0.967) are about 0.15 macro-F1 above the Random Forest and about 0.21 above KNN and the Decision Tree. The classes look like bands of one exam score that depends roughly linearly on the features, which a linear model fits directly. Trees must approximate it with axis-aligned splits and KNN gives the many weak features the same weight as the strong ones. We did not test this explanation directly.
2. **Logistic Regression and SVM are tied.** Their test difference (0.002) is far smaller than the sampling error of a 991-row test set (about 0.005 in accuracy), and CV ranked them the other way round (SVM 0.968 vs Logistic Regression 0.965). We report Logistic Regression as the best test score, but we cannot claim it is better than the SVM. It is the simpler model and gives class probabilities.
3. **Most errors are between neighbouring classes.** Low is mistaken for Medium and High for Medium. A Low student predicted as High never occurred for any model, and a High student predicted as Low occurred twice for every model. The remaining errors of the linear models are students close to a class cut-off.
4. **KNN and the Random Forest miss Low and High.** They lean towards the large Medium class (Medium recall 0.92 and 0.96, but Low recall only 0.60 and 0.67). The Decision Tree is more balanced across classes (recall 0.72 to 0.78) but weaker everywhere.
5. **No sign of over-fitting to the validation folds.** The CV-to-test gaps are between -0.021 and +0.025. The two largest (KNN and Decision Tree) are within the fold-to-fold standard deviation of those models (0.013 to 0.014) plus the sampling noise of the test file. The test results agree with the CV ranking of the models.
6. **Feature importance.** Attendance and Hours_Studied are the main drivers, followed by Previous_Scores. Most categorical features add little on their own, but dropping features lowers the score (section 3), so they still carry some information in combination.

### Limitations

- Only one test file and one seed. Differences smaller than about 0.01 should not be read as real.
- Hyperparameters and feature counts were chosen on the same cross-validation folds that we report, so the CV scores are slightly optimistic. Nested cross-validation would remove this. The test results are not affected.
- The SVM's best C is at the edge of its grid.
- Feature importances show dependence, not cause: a student who studies more is not shown to score higher *because* of it.

## 7. Reproducibility

```
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Run the notebooks in `notebooks/` in numeric order. `06_final_evaluation.ipynb` has two safety switches. With the default `DRY_RUN = True` it uses a holdout from the training file and never opens the test file. The real run needs `DRY_RUN = False` and `CONFIRM_FREEZE = True`. It then writes the files below.

| What | Where |
|---|---|
| Source code | `src/`, `notebooks/` |
| Trained models (joblib) | `outputs/final_logistic_regression.joblib`, `final_svm.joblib`, `final_knn.joblib`, `final_decision_tree.joblib`, `final_random_forest.joblib` |
| Metrics, seed, split sizes, versions | `outputs/metrics.json` |
| Result table | `outputs/final_results.csv` |
| Figures | `figures/` |
| Library versions | `requirements.txt` |
