# Member 3 – Visualization and Feature Selection

## 1. Objective

The objective of this stage is to explore the cleaned training data, visualize relationships between features, identify important predictors of student achievement, and evaluate different feature selection methods.

The analysis uses the training dataset after applying the cleaning function provided by Member 2.

**Dataset Overview:**
- Total samples: 5,613
- Total original columns: 21
- Numerical features: 6
- Categorical features: 14
- Target variable: Achievement_Level

---

## 2. Data Visualization

### 2.1 Class Distribution

![Class Distribution](../figures/class_distribution.png)

**Insight:** The Medium achievement class represents the largest group (2,999 students; 53.4%), followed by High (1,380; 24.6%) and Low (1,234; 22.0%). This indicates class imbalance in the target distribution.

### 2.2 Numerical Features – Histograms

![Numerical Histograms](../figures/numeric_histograms_by_class.png)

**Insights:**

- **Hours_Studied:** High-achievement students tend to have higher study hours, while Low-achievement students are more concentrated at lower values.
- **Attendance:** The distributions show a clear shift toward higher attendance values for the High achievement class.
- **Previous_Scores:** High-achievement students show a greater concentration at higher previous-score values, although the distributions overlap.
- **Tutoring_Sessions:** The distributions are concentrated at relatively low numbers of sessions, with some differences between achievement classes.
- **Sleep_Hours:** The distributions overlap considerably across all three classes.
- **Physical_Activity:** The distributions are highly similar across achievement classes, with most observations concentrated around 2–4 activity units.

### 2.3 Numerical Features – Boxplots

![Numerical Boxplots](../figures/numeric_boxplots_by_class.png)

**Insights:**

- **Hours_Studied:** Median study hours increase from Low to Medium and High achievement levels.
- **Attendance:** Median attendance increases clearly across the three achievement classes, showing one of the strongest visual differences.
- **Sleep_Hours:** The median is approximately 7 hours across all three classes, with similar distributions.
- **Previous_Scores:** The median increases from Low to High achievement, although there is considerable overlap.
- **Tutoring_Sessions:** The High achievement class has a slightly higher median number of tutoring sessions, while the distributions still overlap.
- **Physical_Activity:** The median is approximately 3 across all classes, indicating little visible difference.

Outliers are visible in some numerical features. They were not automatically removed because extreme values are not necessarily data errors.

### 2.4 Categorical Features by Achievement Class

The following count plots compare achievement-class counts across the categorical feature levels.

![Access to Resources](../figures/categorical_Access_to_Resources.png)

**Insight:** Compares achievement-class counts across different access-to-resources levels.

![Commute Mode](../figures/categorical_Commute_Mode.png)

**Insight:** Shows how achievement-class counts are distributed across commute modes.

![Distance from Home](../figures/categorical_Distance_from_Home.png)

**Insight:** Compares achievement-class distributions across distance-from-home categories.

![Extracurricular Activities](../figures/categorical_Extracurricular_Activities.png)

**Insight:** Compares achievement-class counts between students with and without extracurricular activities.

![Family Income](../figures/categorical_Family_Income.png)

**Insight:** Shows the distribution of achievement classes across family-income categories.

![Gender](../figures/categorical_Gender.png)

**Insight:** Compares achievement-class counts across gender categories.

![Internet Access](../figures/categorical_Internet_Access.png)

**Insight:** Shows achievement-class distributions among students with different internet-access statuses.

![Learning Disabilities](../figures/categorical_Learning_Disabilities.png)

**Insight:** Compares achievement-class counts across learning-disability categories.

![Motivation Level](../figures/categorical_Motivation_Level.png)

**Insight:** Shows how achievement-class counts are distributed across motivation levels.

![Parental Education Level](../figures/categorical_Parental_Education_Level.png)

**Insight:** Compares achievement-class distributions across parental education levels.

![Parental Involvement](../figures/categorical_Parental_Involvement.png)

**Insight:** Shows achievement-class counts across parental-involvement categories.

![Peer Influence](../figures/categorical_Peer_Influence.png)

**Insight:** Compares achievement-class distributions across peer-influence categories.

![School Type](../figures/categorical_School_Type.png)

**Insight:** Shows achievement-class counts across the different school types.

![Teacher Quality](../figures/categorical_Teacher_Quality.png)

**Insight:** Compares achievement-class distributions across teacher-quality categories.

**Note:** These plots show raw counts. Since the target classes are imbalanced, within-category proportions should also be considered when interpreting differences. These categorical captions are descriptive and should be refined after detailed visual inspection.

### 2.5 Correlation Heatmap

![Correlation Heatmap](../figures/correlation_heatmap.png)

**Insight:** The displayed off-diagonal correlation coefficients are close to zero (approximately -0.02 to +0.02), indicating negligible pairwise linear correlations among the six numerical features.

### 2.6 Feature Pair Analysis

![Attendance vs Hours Studied](../figures/attendance_vs_hours.png)

**Insight:** The scatter plot compares attendance and study hours, with observations colored by achievement class. The dense distribution of points makes individual observations overlap, so the plot should be interpreted alongside the correlation analysis.

Correlation does not prove causation.

---

## 3. Feature Selection Methods

Four feature selection approaches were evaluated:

1. Correlation Filter.
2. Mutual Information.
3. Recursive Feature Elimination (RFE).
4. L1 Regularization.

The baseline model used Logistic Regression with all 23 transformed features.

**Baseline Performance:**

- Cross-validation: Stratified 5-Fold.
- Random State: 42.
- Evaluation Metric: Macro F1.
- Macro-F1: 0.962 ± 0.003.

### 3.1 Correlation Filter

Configuration:
- Absolute correlation threshold: 0.90.
- Original transformed features: 23.

Results:
- Selected features: 23.
- Removed features: 0.
- Macro-F1: 0.962 ± 0.003.

**Insight:** No transformed feature pair exceeded the selected absolute correlation threshold, so all 23 features were retained. Model performance remained unchanged.

### 3.2 Mutual Information

Mutual Information estimates how much information each feature provides about the target variable.

**Top Individual Feature Scores:**

| Feature | MI Score |
|---|---:|
| Attendance | 0.231695 |
| Hours_Studied | 0.118812 |
| Previous_Scores | 0.017662 |
| Access_to_Resources | 0.016508 |
| Parental_Involvement | 0.010976 |
| Tutoring_Sessions | 0.009308 |
| Parental_Education_Level | 0.007292 |
| Distance_from_Home | 0.005781 |

**Cross-Validation Results:**

| Selected Features | Macro-F1 |
|---:|---:|
| 5 | 0.799 ± 0.018 |
| 10 | 0.849 ± 0.015 |
| 15 | 0.912 ± 0.034 |
| 20 | 0.954 ± 0.011 |
| 23 | 0.962 ± 0.003 |

**Insight:** Attendance and Hours_Studied achieved the highest individual Mutual Information scores. However, retaining all 23 features achieved the best observed cross-validation performance.

### 3.3 Recursive Feature Elimination (RFE)

RFE uses a machine learning estimator to recursively eliminate less important features.

**Cross-Validation Results:**

| Selected Features | Macro-F1 |
|---:|---:|
| 5 | 0.784 ± 0.011 |
| 10 | 0.865 ± 0.015 |
| 15 | 0.947 ± 0.007 |
| 20 | 0.963 ± 0.003 |
| 23 | 0.962 ± 0.003 |

RFE selected 20 features and removed:

- bin__School_Type
- nom__Commute_Mode_Bicycle
- nom__Commute_Mode_Bus

**Insight:** RFE retained 20 features and achieved 0.963 ± 0.003 Macro-F1, maintaining performance very close to the baseline while reducing the feature count.

### 3.4 L1 Regularization

L1 Regularization uses a penalty to encourage some model coefficients to become zero.

The best observed configuration corresponded to C = 0.1 in the earlier parameter notation (equivalent to alpha = 10 in the updated API).

**Selected Features:**

1. Attendance
2. Hours_Studied
3. Access_to_Resources
4. Parental_Involvement
5. Internet_Access
6. Learning_Disabilities
7. Previous_Scores
8. Tutoring_Sessions

Results:
- Original transformed features: 23.
- Selected features: 8.
- Macro-F1: 0.848 ± 0.018.

**Insight:** L1 reduced the feature set from 23 to 8 features, but this reduction came with a noticeable decrease in predictive performance.

---

## 4. Feature Selection Stability – Bonus Analysis

Feature selection stability was evaluated across five training folds using:

- Mutual Information (Top 20).
- RFE (Top 20).
- L1 Regularization.

Attendance, Hours_Studied, Previous_Scores, Access_to_Resources, Parental_Involvement, Internet_Access, Learning_Disabilities, and Tutoring_Sessions were selected in all five folds by all three methods.

**Insight:** These eight features showed consistent selection across all three methods and all five folds, while other features had more method-dependent selection patterns.

The full results are saved in:

`feature_selection_stability.csv`

---

## 5. Permutation Feature Importance – Bonus Analysis

Permutation importance measures how much validation performance decreases when the values of a feature are randomly shuffled.

![Permutation Feature Importance](../figures/permutation_importance.png)

**Top Results:**

| Feature | Mean Importance |
|---|---:|
| Attendance | 0.460581 |
| Hours_Studied | 0.343742 |
| Access_to_Resources | 0.120445 |
| Previous_Scores | 0.114851 |
| Parental_Involvement | 0.113851 |
| Tutoring_Sessions | 0.094358 |

School_Type, Sleep_Hours, Gender, and Commute_Mode had importance values close to zero.

**Insight:** Attendance and Hours_Studied were the most influential features for the baseline Logistic Regression model, as shuffling them caused the largest decreases in validation Macro-F1.

Permutation importance measures model reliance, not causal influence.

---

## 6. Overall Comparison

| Method | Selected Features | Macro-F1 |
|---|---:|---:|
| Baseline | 23 | 0.962 ± 0.003 |
| Correlation Filter | 23 | 0.962 ± 0.003 |
| Mutual Information – Top 20 | 20 | 0.954 ± 0.011 |
| Mutual Information – Top 23 | 23 | 0.962 ± 0.003 |
| RFE – Top 20 | 20 | 0.963 ± 0.003 |
| L1 Regularization | 8 | 0.848 ± 0.018 |

### Overall Findings

- Correlation Filter removed no features at the 0.90 threshold.
- Mutual Information identified Attendance and Hours_Studied as the highest-scoring individual features.
- RFE achieved the best observed Macro-F1 using 20 features.
- L1 selected only eight features but reduced predictive performance.
- Stability analysis showed that Attendance and Hours_Studied were selected consistently across methods and folds.
- Permutation importance confirmed that the baseline model relied heavily on Attendance and Hours_Studied.

RFE is a promising compact feature set. However, its 0.001 difference from the baseline is too small to establish a reliable performance improvement without further statistical evaluation.

---

## 7. Methodology and Limitations

- All feature selection and cross-validation experiments used the training dataset.
- The test dataset was not used during feature selection or cross-validation.
- Preprocessing and feature selection were placed inside cross-validation pipelines where applicable.
- Feature selection stability was evaluated across five folds.
- Permutation importance was calculated on validation folds using ten shuffling repeats per feature.
- Visualization was performed on the cleaned training data while preserving original categorical labels.
- Missing values were not imputed specifically for visualization; plotting functions handled available observations.
- The best K and regularization settings were explored using the same cross-validation results. Therefore, reported best configurations are exploratory and may be optimistic.
- A nested cross-validation evaluation is recommended for a less biased final comparison.
- Correlation and permutation importance results describe statistical association and model reliance; they do not establish causal relationships.

---

## 8. Conclusion

The analysis highlighted Attendance and Hours_Studied as the most consistently informative features across visual exploration, Mutual Information, L1 selection, feature selection stability, and permutation importance.

RFE achieved a similar Macro-F1 to the baseline while reducing the transformed feature set from 23 to 20 features. L1 achieved a larger reduction to eight features but with lower predictive performance.

These findings demonstrate that feature selection should balance model simplicity and predictive performance rather than focusing only on reducing the number of features.