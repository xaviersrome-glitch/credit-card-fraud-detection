---
title: "Credit Card Fraud Detection: Project 2 Report"
author: "Xavier Romero (xr34@njit.edu), individual project"
date: "December 2026"
---

# 1. Goal

My approved proposal asked one question: can a model catch most credit card fraud without flagging a lot of normal purchases? I set two measurable goals: beat a plain logistic regression baseline on test data the model never saw, and reach a test PR-AUC of at least 0.80. I also wanted to measure the result in dollars, not only in scores.

**Short answer: yes.** The tuned XGBoost model reached a test PR-AUC of **0.834** against the baseline's **0.698**. But the dollar analysis showed something I didn't expect: almost every model saves about the same money, so the better score did not turn into much more money on this data.

# 2. Data

Kaggle "Credit Card Fraud Detection" (ULB): 284,807 transactions over two days in September 2013 with 492 cases of fraud (0.17%). V1-V28 are anonymized; Time and Amount are original values.

Observations:

- No missing values; 1,081 exact duplicate transactions (19 fraud). These were deleted prior to splitting the data, resulting in 283,726 rows, with 473 fraud cases.
- Fraud transactions do not always occur for larger purchases. Legitimate transactions have a median price of $22.00 vs fraud of $9.25. Fraud transactions have a larger average purchase price of $122 as compared to $88. Amount was log-transformed because of extreme values.
- Legitimate purchases vary by time of day; fraud purchases vary much less.
- The best separation is provided by V14, V4, V11, V12, V10 (1.6 to 2.3 standard deviations apart).

# 3. Method

- **Split:** stratified 60/20/20 (seed 42). The test set contains 56,746 transactions with 95 frauds, hence single model results may not be accurate.
- **No leakage:** Scaling and SMOTE are inside each pipeline, fit on train data only. Model, parameters and threshold chosen on validation. Test used once.
- **Models:** Logistic regression, Random forest, XGBoost, with no sampling/weighting, with class weight, and SMOTE (frauds to 10% of legit cases), plus a 24-combination grid for XGBoost. 10 models in total.
- **Cutoff:** highest F1, lowest cutoff for 90% precision, highest net value in dollars.
- **Dollar calculation:** saving equals fraud value, cost per flag is $5 (assumed value, performed sensitivity analysis with $1, $2.50, $10, $25).

# 4. Results

| Test set (95 fraud) | PR-AUC | ROC-AUC | F1 (tuned cutoff) | Caught / false alarms at $ cutoff | Net $ saved |
|---|---|---|---|---|---|
| LogReg (baseline) | 0.698 | 0.949 | 0.787 | 74 / 24 | $10,236 |
| Best random forest (+ SMOTE) | 0.823 | 0.967 | 0.841 | 73 / 5 | $10,584 |
| XGBoost, untuned | 0.830 | 0.964 | 0.822 | 79 / 71 | $10,243 |
| **XGBoost (tuned)** | **0.834** | **0.976** | **0.854** | **78 / 20** | $10,495 |

The full table for all ten models is in the README and `results/metrics_test.csv`.

![Precision-recall curves on the test set](../results/figures/05_pr_curves_test.png){width=62%}

![Precision-recall curves on the test set](../results/figures/05_pr_curves_test.png){width=62%}

- **Goal accomplished,** +0.136 above baseline. The bootstrap range for the improvement is +0.07 to +0.21, which confirms the improvement. The model's own PR-AUC range is 0.76 to 0.90, so other splits of the data may be slightly under 0.80.
- **Cutoff plays as much of a role as the model.** At cutoff 0.5, 69 of 95 frauds are caught with 1 false alarm. At cutoff 0.027 (dollar), 78 of 95 are caught with 20 false alarms. Logistic regression with class weights has an F1 score of 0.09 at cutoff 0.5, and 0.82 with the best cutoff.

# 5. What didn't work

- Treating the imbalance barely helped tree-based models (XGBoost 0.830; weights 0.826; SMOTE 0.827). Random Forest improved by about 0.02. I initially believed that SMOTE was needed, but actually adjusting the cutoff was sufficient.
- Improving PR-AUC didn't have much effect on the dollar value of frauds caught. For all models this was between $10,200-$11,100 of the total of $14,766. The best model failed to catch 17 frauds which appeared standard (scoring approximately 0.0001), while the baseline failed to catch 16 of the same frauds. 8 of the 12 frauds exceeding $500 were caught by both the best model and the baseline. LogReg + SMOTE produced the largest dollar value saved ($11,070); however, its lead represents only 1 or 2 of the 95 frauds.
- This small dollar advantage of the tuned model over the baseline is consistent regardless of review cost (approximately $660 more at a cost of $1, and $630 more at a cost of $25).
- Validation was higher than test (0.892 vs 0.834) because of noise and selection of the model based on its validation score.
- ROC-AUC would have missed this (0.94-0.98 for all models compared to PR-AUC ranging from 0.68-0.83).

# 6. Limitations

- Two days of data from 2013 on one processor. A random split is used here, so time is not taken into account. It is more difficult and realistic to train on day 1 data and test on day 2 data.
- Variables V1-V28 are anonymized, so I don't know what they represent, but I can see that V14, V10, and V12 matter most to the model.
- I assumed a review cost of $5. The cost of a fraud is probably more than the amount of the fraud due to costs such as customer trust, so the cutoff would actually be lower.

# 7. Working with an AI coding agent

- It was quick with initial setup, script downloads, building pipelines and charts.
- Only after running code did it begin to fix its own bugs: slow cutoff search, overwriting quick modes, and incorrect labels on charts.
- What was nice was that it didn't stop at "works on my machine." Testing from a fresh clone uncovered that Python 3.11 breaks things, there are Linux-only packages, and that you need to be logged into Kaggle.
- The headline number can be deceptive. The flat dollar metrics and the gap between validation and test scores (0.892 vs 0.834) show the full picture.
