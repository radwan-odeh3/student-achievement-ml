# Member 3 – Visualization and Feature Selection

## 1. Objective

The objective of this stage is to explore the cleaned training dataset, visualize relationships between student-related features and achievement levels, identify informative predictors, and evaluate different feature selection techniques.

This stage builds on the data cleaning and preprocessing implementation provided by Member 2.

### Dataset Overview

- Total samples: 5,613
- Total original columns: 21
- Numerical features: 6
- Categorical features: 14
- Target variable: `Achievement_Level`
- Original predictor columns: 20
- Transformed predictor columns: 23

All visualization and feature selection experiments were conducted using the training dataset.

---

## 2. Data Visualization

The visualization stage explores the distribution of student achievement levels and examines how numerical and categorical features vary across the three target classes: Low, Medium, and High.

### 2.1 Class Distribution

![Class Distribution](../figures/class_distribution.png)

**Insight:**

The Medium achievement class represents the largest group, with 2,999 students (53.4%), followed by High with 1,380 students (24.6%) and Low with 1,234 students (22.0%).

This indicates an imbalance in the target class distribution, with Medium representing more than half of the training samples.

### 2.2 Numerical Features – Histograms

![Numerical Histograms](../figures/numeric_histograms_by_class.png)

The histograms visualize the distributions of the six numerical features across the three achievement classes.

**Feature-level insights:**

- **Hours_Studied:** The High achievement distribution is shifted toward higher study-hour values, while Low-achievement students are more concentrated at lower values. Medium generally lies between the two.
- **Attendance:** A noticeable shift toward higher attendance percentages appears for the High achievement class. Low-achievement students are more concentrated at lower attendance values.
- **Previous_Scores:** High-achievement students show a greater concentration at higher previous-score values. However, the three distributions still overlap considerably.
- **Tutoring_Sessions:** Most students have relatively few tutoring sessions. Some differences are visible across classes, but substantial overlap remains.
- **Sleep_Hours:** The distributions are highly similar across Low, Medium, and High achievement classes, particularly around 6–8 hours.
- **Physical_Activity:** The distributions show similar patterns across all three classes, with most observations concentrated around 2–4 activity units.

**Overall Insight:**

Hours_Studied and Attendance display the clearest distribution differences across achievement classes. Previous_Scores and Tutoring_Sessions show more moderate differences, whereas Sleep_Hours and Physical_Activity exhibit highly overlapping distributions.

### 2.3 Numerical Features – Boxplots

![Numerical Boxplots](../figures/numeric_boxplots_by_class.png)

Boxplots provide a comparison of the medians, interquartile ranges, variability, and potential outliers of numerical features across achievement classes.

**Feature-level insights:**

- **Hours_Studied:** The median increases from approximately 16 hours for Low, to 20 for Medium, and 24 for High achievement. This shows a clear increasing pattern across the classes.
- **Attendance:** The median increases from approximately 67% for Low, to 80% for Medium, and 92% for High achievement. This is one of the clearest visual differences in the numerical analysis.
- **Sleep_Hours:** The median remains approximately 7 hours across all three classes, with similar interquartile ranges.
- **Previous_Scores:** The median increases from approximately 70 for Low, to 75 for Medium, and 81 for High achievement. Although this pattern is visible, the distributions overlap.
- **Tutoring_Sessions:** The High achievement class has a slightly higher median, approximately 2 sessions, compared with approximately 1 session for Low and Medium.
- **Physical_Activity:** The median remains approximately 3 across all three classes, indicating little visible difference in the central values.

Outliers are visible in some numerical features, particularly Hours_Studied, Attendance, and Tutoring_Sessions. These observations were not automatically removed because extreme values are not necessarily data errors.

**Overall Insight:**

Attendance and Hours_Studied show the clearest increases in median values from Low to Medium and High achievement. Previous_Scores also shows a gradual increase, while Sleep_Hours and Physical_Activity have similar medians across classes.

### 2.4 Categorical Features by Achievement Class

Categorical count plots were created to compare the number of Low, Medium, and High achievement students across the levels of each categorical feature.

The following observations describe the raw counts shown in the plots.

#### 2.4.1 Access to Resources

![Access to Resources](../figures/categorical_Access_to_Resources.png)

**Insight:**

Medium achievement has the largest raw count across all resource-access categories. The High achievement count is higher in the High access category than in the Low access category.

#### 2.4.2 Commute Mode

![Commute Mode](../figures/categorical_Commute_Mode.png)

**Insight:**

Medium achievement has the largest raw count across all four commute modes. Walk also represents the largest overall commute group by raw student count.

#### 2.4.3 Distance from Home

![Distance from Home](../figures/categorical_Distance_from_Home.png)

**Insight:**

The Near category contains the largest number of students, followed by Moderate and Far. Medium achievement has the highest raw count in each category.

#### 2.4.4 Extracurricular Activities

![Extracurricular Activities](../figures/categorical_Extracurricular_Activities.png)

**Insight:**

The Yes category contains more students than the No category across all three achievement levels, indicating a larger number of observations among students participating in extracurricular activities.

#### 2.4.5 Family Income

![Family Income](../figures/categorical_Family_Income.png)

**Insight:**

The Low and Medium family-income categories contain larger numbers of students than the High-income category. Medium achievement has the largest raw count across all three income categories.

#### 2.4.6 Gender

![Gender](../figures/categorical_Gender.png)

**Insight:**

The Male category has higher raw student counts than the Female category across all three achievement classes.

#### 2.4.7 Internet Access

![Internet Access](../figures/categorical_Internet_Access.png)

**Insight:**

Most students belong to the Yes internet-access category, while the No category contains substantially fewer observations.

#### 2.4.8 Learning Disabilities

![Learning Disabilities](../figures/categorical_Learning_Disabilities.png)

**Insight:**

The No category contains substantially more students than the Yes category. Medium achievement has the largest raw count in both categories.

#### 2.4.9 Motivation Level

![Motivation Level](../figures/categorical_Motivation_Level.png)

**Insight:**

Medium motivation is the most frequent category by total student count. Medium achievement also has the largest raw count across the three motivation levels.

#### 2.4.10 Parental Education Level

![Parental Education Level](../figures/categorical_Parental_Education_Level.png)

**Insight:**

High School is the most frequent parental education category, followed by College and Postgraduate. Medium achievement has the largest raw count in each category.

#### 2.4.11 Parental Involvement

![Parental Involvement](../figures/categorical_Parental_Involvement.png)

**Insight:**

Medium parental involvement has the largest total student count. Medium achievement also represents the largest class across the three parental-involvement levels.

#### 2.4.12 Peer Influence

![Peer Influence](../figures/categorical_Peer_Influence.png)

**Insight:**

Neutral and Positive peer-influence categories contain more students than Negative. The Positive category shows the largest raw count of High-achievement students.

#### 2.4.13 School Type

![School Type](../figures/categorical_School_Type.png)

**Insight:**

Public schools contain substantially more observations than Private schools. Medium achievement has the largest raw count in both school types.

#### 2.4.14 Teacher Quality

![Teacher Quality](../figures/categorical_Teacher_Quality.png)

**Insight:**

Medium teacher quality is the most frequent category. Medium achievement also has the highest raw count across the three teacher-quality levels.

**Categorical Visualization Interpretation Note:**

These count plots display raw numbers rather than normalized percentages. Since Medium achievement is the largest target class overall, its bars are expected to be higher in many categories.

Therefore, these observations describe the distribution of samples and should not be interpreted as direct evidence that a particular categorical level increases the probability of high achievement.

Within-category percentages or statistical tests would be needed for more rigorous comparisons between categorical groups.

### 2.5 Correlation Heatmap

![Correlation Heatmap](../figures/correlation_heatmap.png)

The correlation heatmap examines pairwise Pearson correlations among the six numerical features.

**Insight:**

The displayed off-diagonal correlation coefficients are very close to zero, approximately between -0.02 and +0.02. This indicates negligible pairwise linear correlations among the numerical predictors in the training data.

No strong linear relationships were observed between the numerical feature pairs at the displayed precision.

The diagonal values equal 1.00 because each feature is perfectly correlated with itself.

### 2.6 Feature Pair Analysis – Attendance vs Hours Studied

![Attendance vs Hours Studied](../figures/attendance_vs_hours.png)

The scatter plot examines the relationship between study hours and attendance percentage, with observations colored by achievement class.

**Insight:**

The scatter plot contains dense overlapping observations across the three achievement classes. Hours_Studied and Attendance are represented by many discrete and repeated values, resulting in overlapping points.

The plot does not show clear separation between achievement classes based on these two features alone. This visualization complements the correlation heatmap, where their pairwise linear correlation is close to zero.

Although both variables are individually informative for predicting achievement, their pairwise correlation with each other is negligible in this dataset.

Correlation and visual association do not establish causation.

---

## 3. Feature Selection Methods

Four feature selection approaches were implemented and evaluated:

1. Correlation Filter.
2. Mutual Information.
3. Recursive Feature Elimination (RFE).
4. L1 Regularization.

The purpose was to identify informative predictors and examine whether reducing the number of transformed features could maintain predictive performance.

### 3.1 Baseline Model

The baseline model used Logistic Regression with all 23 transformed predictor features.

**Configuration:**

- Model: Logistic Regression.
- Maximum iterations: 2000.
- Cross-validation: Stratified 5-Fold.
- Random State: 42.
- Evaluation metric: Macro F1.
- Training dataset only.

**Baseline Result:**

Macro-F1: **0.962 ± 0.003**

This result provides the reference for comparing the feature selection methods.

### 3.2 Correlation Filter

The Correlation Filter removes transformed features whose absolute pairwise correlation exceeds a specified threshold.

**Configuration:**

- Absolute correlation threshold: 0.90.
- Original transformed features: 23.

**Results:**

- Selected features: 23.
- Removed features: 0.
- Macro-F1: 0.962 ± 0.003.

**Insight:**

No transformed feature pair exceeded the absolute correlation threshold of 0.90. Therefore, all 23 features were retained, and the model performance remained unchanged compared with the baseline.

This indicates that the selected threshold did not identify highly redundant transformed feature pairs in this experiment.

### 3.3 Mutual Information

Mutual Information estimates the amount of information a feature provides about the target variable. It can capture relationships beyond simple linear correlation.

The method was evaluated using different numbers of top-ranked features.

#### Individual Mutual Information Ranking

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

#### Cross-Validation Results

| Selected Features | Macro-F1 | Standard Deviation |
|---:|---:|---:|
| 5 | 0.799 | 0.018 |
| 10 | 0.849 | 0.015 |
| 15 | 0.912 | 0.034 |
| 20 | 0.954 | 0.011 |
| 23 | 0.962 | 0.003 |

**Insight:**

Attendance and Hours_Studied achieved the highest individual Mutual Information scores, showing that they provide the largest individual information scores about the achievement target.

Model performance improved as more features were retained. The best observed performance was achieved using all 23 transformed features, with a Macro-F1 of 0.962 ± 0.003.

This suggests that lower-ranked features may still contribute useful information when combined with other predictors.

### 3.4 Recursive Feature Elimination (RFE)

Recursive Feature Elimination is a wrapper-based feature selection method that repeatedly trains an estimator and removes features with lower importance until the desired number of features remains.

Logistic Regression was used as the RFE estimator.

#### Cross-Validation Results

| Selected Features | Macro-F1 | Standard Deviation |
|---:|---:|---:|
| 5 | 0.784 | 0.011 |
| 10 | 0.865 | 0.015 |
| 15 | 0.947 | 0.007 |
| 20 | 0.963 | 0.003 |
| 23 | 0.962 | 0.003 |

RFE selected 20 transformed features and excluded:

- `bin__School_Type`
- `nom__Commute_Mode_Bicycle`
- `nom__Commute_Mode_Bus`

#### Insight

RFE achieved the best observed Macro-F1 of 0.963 ± 0.003 using 20 features instead of 23.

This represents a reduction of three transformed columns while maintaining performance very close to the baseline.

However, the absolute difference from the baseline is only 0.001, so this result should be interpreted as comparable performance rather than a proven improvement.

### 3.5 L1 Regularization

L1 Regularization is an embedded feature selection approach that encourages sparse model coefficients, helping identify a smaller subset of informative features.

A Logistic Regression estimator with L1 regularization was used inside a SelectFromModel selector.

The selection threshold was set to the mean feature importance.

The best observed configuration corresponded to the earlier C parameter value of 0.1, equivalent to alpha = 10 in the updated scikit-learn API.

#### Selected Features

1. `num__Attendance`
2. `num__Hours_Studied`
3. `ord__Access_to_Resources`
4. `ord__Parental_Involvement`
5. `bin__Internet_Access`
6. `bin__Learning_Disabilities`
7. `num__Previous_Scores`
8. `num__Tutoring_Sessions`

#### Results

- Original transformed features: 23.
- Selected features: 8.
- Macro-F1: 0.848 ± 0.018.

**Insight:**

L1 reduced the number of transformed features from 23 to 8, achieving a substantial reduction in dimensionality.

However, this reduction came with a noticeable decrease in predictive performance compared with the baseline.

This illustrates the trade-off between model simplicity and predictive performance.

---

## 4. Feature Selection Stability – Bonus Analysis

Feature Selection Stability was evaluated across five training folds to examine whether different feature selection methods consistently selected the same features across different training subsets.

The analysis included:

- Mutual Information with Top 20 features.
- RFE with Top 20 features.
- L1 Regularization using the selected configuration.

#### Key Findings

Eight features were selected in all five folds by all three methods:

1. Attendance.
2. Hours_Studied.
3. Previous_Scores.
4. Tutoring_Sessions.
5. Access_to_Resources.
6. Parental_Involvement.
7. Internet_Access.
8. Learning_Disabilities.

All eight features achieved a 100% selection frequency across the five folds for Mutual Information, RFE, and L1.

Other features showed more method-dependent selection frequencies. For example, Physical_Activity was selected in 2/5 Mutual Information folds and 5/5 RFE folds, but not by L1.

**Insight:**

Attendance and Hours_Studied demonstrated consistent selection across all three methods and all five folds.

The eight shared features also achieved 100% selection frequency across the evaluated methods, providing evidence of stable selection under the chosen configurations.

The complete fold-level selection frequencies are saved in:

`feature_selection_stability.csv`

---

## 5. Permutation Feature Importance – Bonus Analysis

Permutation Feature Importance was applied to the baseline Logistic Regression pipeline to evaluate how much the model depended on each original predictor.

For every validation fold, one feature was randomly shuffled across its observations, and the resulting decrease in validation Macro-F1 was measured.

Ten permutation repeats were performed for each feature within each fold.

![Permutation Feature Importance](../figures/permutation_importance.png)

#### Top Results

| Feature | Mean Importance | Fold-to-Fold Std |
|---|---:|---:|
| Attendance | 0.460581 | 0.010189 |
| Hours_Studied | 0.343742 | 0.010259 |
| Access_to_Resources | 0.120445 | 0.009370 |
| Previous_Scores | 0.114851 | 0.007810 |
| Parental_Involvement | 0.113851 | 0.006826 |
| Tutoring_Sessions | 0.094358 | 0.001184 |

The following features showed importance values close to zero:

- School_Type.
- Sleep_Hours.
- Gender.
- Commute_Mode.

Some features had slightly negative importance values, meaning their shuffling produced a very small increase in validation performance rather than a decrease.

These values were close to zero and should be interpreted as negligible measured model reliance rather than evidence that the features are harmful.

**Insight:**

Attendance and Hours_Studied had the largest permutation importance scores. Randomly shuffling either feature caused a substantial decrease in validation Macro-F1, indicating that the baseline model relied heavily on their information.

These findings are consistent with the Mutual Information ranking and the visual patterns observed in the numerical plots.

Permutation importance measures model reliance, not causal influence.

The complete results are saved in:

`permutation_importance.csv`

---

## 6. Overall Feature Selection Comparison

The following table summarizes the observed performance of the baseline and feature selection experiments.

| Method | Configuration | Features | Macro-F1 |
|---|---|---:|---:|
| Baseline | All Features | 23 | 0.962 ± 0.003 |
| Correlation Filter | Threshold 0.90 | 23 | 0.962 ± 0.003 |
| Mutual Information | Top 5 | 5 | 0.799 ± 0.018 |
| Mutual Information | Top 10 | 10 | 0.849 ± 0.015 |
| Mutual Information | Top 15 | 15 | 0.912 ± 0.034 |
| Mutual Information | Top 20 | 20 | 0.954 ± 0.011 |
| Mutual Information | Top 23 | 23 | 0.962 ± 0.003 |
| RFE | Top 5 | 5 | 0.784 ± 0.011 |
| RFE | Top 10 | 10 | 0.865 ± 0.015 |
| RFE | Top 15 | 15 | 0.947 ± 0.007 |
| RFE | Top 20 | 20 | 0.963 ± 0.003 |
| RFE | Top 23 | 23 | 0.962 ± 0.003 |
| L1 Regularization | Selected by L1 | 8 | 0.848 ± 0.018 |

### Overall Findings

- The Correlation Filter removed no features at the selected 0.90 threshold.
- Mutual Information ranked Attendance and Hours_Studied as the highest-scoring individual features.
- RFE achieved the best observed Macro-F1 using 20 transformed features.
- L1 reduced the feature set to eight features but showed lower predictive performance.
- Feature selection stability showed that Attendance and Hours_Studied were consistently selected across all three evaluated methods.
- Permutation importance identified Attendance and Hours_Studied as the most influential features for the baseline model.

**Overall Interpretation:**

RFE represents a promising compact feature set because it reduced the transformed feature count from 23 to 20 while maintaining performance close to the baseline.

However, the difference between RFE and the baseline is only 0.001 Macro-F1, and both have the same displayed standard deviation. Therefore, the observed difference does not establish a statistically reliable improvement.

L1 offers a much smaller feature set, but the reduction is accompanied by a greater loss in predictive performance.

These results demonstrate that feature selection involves balancing model simplicity and predictive performance rather than minimizing the number of features alone.

---

## 7. Methodology and Limitations

The following considerations apply to the experiments:

- All visualization, feature selection, stability, and permutation experiments used the training dataset.
- The separate test dataset was not used during model selection or cross-validation.
- The baseline and feature selection evaluation used Stratified 5-Fold Cross-Validation with shuffle enabled and random state 42.
- Preprocessing was included inside the relevant cross-validation pipelines to avoid fitting preprocessing transformations on validation folds.
- Feature selection steps used within-CV training folds where applicable.
- Full-data feature rankings were generated for reporting and interpretation after the selection experiments; they were not used to fit the validation folds.
- Feature selection stability was evaluated using the same five-fold strategy.
- Permutation importance was calculated on validation folds using ten shuffling repeats per feature.
- The numerical visualizations used the cleaned data while retaining original feature labels. Missing observations were not separately imputed for visualization.
- Outliers were retained unless already addressed by the team's cleaning function.
- Categorical count plots display raw counts rather than within-category percentages.
- Pearson correlation measures linear pairwise relationships and does not capture every possible type of dependence.
- The selected K values and L1 regularization configuration were explored using the same cross-validation results. The best observed configurations may therefore be optimistic.
- A nested cross-validation evaluation is recommended for a less biased final estimate after hyperparameter and feature-count selection.
- Permutation importance measures dependence of the fitted model on feature information, not causal effects.
- Small differences in cross-validation scores should not be interpreted as statistically significant without further testing.

---

## 8. Conclusion

This analysis explored the cleaned student achievement dataset through numerical and categorical visualizations, correlation analysis, and four feature selection methods.

Attendance and Hours_Studied consistently emerged as the strongest features across multiple analyses. Both showed clear visual differences across achievement classes, achieved the highest Mutual Information scores, were selected consistently by all three stability-tested methods, and produced the largest permutation importance values.

RFE achieved a Macro-F1 of 0.963 ± 0.003 using 20 transformed features, maintaining performance very close to the 23-feature baseline.

L1 reduced the transformed feature set to eight features, but the associated Macro-F1 decreased to 0.848 ± 0.018.

The findings suggest that RFE provides a promising balance between feature reduction and predictive performance, while the broader analysis highlights the importance of evaluating feature selection methods through both predictive metrics and selection stability.

The results also emphasize that statistical association and model importance should not be confused with causal relationships.