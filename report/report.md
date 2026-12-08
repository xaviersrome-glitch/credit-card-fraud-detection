---
title: "Credit Card Fraud Detection: Project 2 Report"
author: "Xavier Romero (xr34@njit.edu), individual project"
date: "December 2026"
---

# 1. Goal

My approved proposal asked one question: can a model catch most credit card fraud without flagging a lot of normal purchases? I set two measurable goals: beat a plain logistic regression baseline on test data the model never saw, and reach a test PR-AUC of at least 0.80. I also wanted to measure the result in dollars, not only in scores.

**Short answer: yes.** The tuned XGBoost model reached a test PR-AUC of **0.834** against the baseline's **0.698**. But the dollar analysis showed something I didn't expect: almost every model saves about the same money, so the better score did not turn into much more money on this data.

# 2. Data

I used the Kaggle "Credit Card Fraud Detection" dataset from ULB: 284,807 transactions over two days in September 2013, 492 of them fraud (0.17%). Twenty-eight of the columns (V1–V28) are anonymized PCA components, so I can't interpret them as real-world features. Only Time and Amount are raw.

What I found when I explored it (`results/eda_summary.json`, figures 01–04):

- **No missing values, but 1,081 exact duplicate rows** (19 of them fraud). I removed them before splitting. If a copy of a transaction ends up in both training and test, the test score is inflated. After removing them: 283,726 rows and 473 fraud.
- **Fraud is not just "big purchases."** The median fraud is $9.25, lower than the median legit purchase ($22.00), but the fraud mean is higher ($122 vs $88) because of a few large frauds. So Amount alone can't separate the classes. I log-transformed it because it is very skewed.
- **Legit purchases follow a day/night cycle; fraud is flatter**, so Time carries some signal.
- **V14, V4, V11, V12, and V10 separate the classes most**: the fraud average sits about 1.6 to 2.3 standard deviations away from the legit average on each one.

# 3. Method

**Split.** Stratified 60/20/20 split into train, validation, and test (seed 42), so each part keeps the 0.17% fraud rate. The test set has 56,746 transactions but only **95 frauds**. That small number shapes how much I can trust any single test result.

**No leakage.** Scaling and SMOTE live inside each model's pipeline, so they are fitted on training rows only. I picked the best model, the XGBoost settings, and every cutoff on the **validation** set, and scored the test set once at the end. My proposal said "SMOTE only on training data," and the pipeline enforces that.

**Models.** Logistic regression, random forest, and XGBoost, each with three ways of handling imbalance: nothing, class weights, and SMOTE (raising fraud to 10% of legit in the training data). On top of that, a 24-setting XGBoost grid search scored on validation PR-AUC. That is ten models in total.

**Cutoffs.** For each model, three cutoffs chosen on validation: the one with the best F1, the lowest one that keeps at least 90% precision, and the one that maximizes net dollars.

**Dollars.** A caught fraud saves its amount. Every flagged transaction costs a review, which I set at **$5**. That number is an assumption, so I re-ran the analysis at $1, $2.50, $10, and $25.

# 4. Results

| Test set (95 fraud) | PR-AUC | ROC-AUC | F1 (tuned cutoff) | Caught / false alarms at $ cutoff | Net $ saved |
|---|---|---|---|---|---|
| LogReg (baseline) | 0.698 | 0.949 | 0.787 | 74 / 24 | $10,236 |
| Best random forest (+ SMOTE) | 0.823 | 0.967 | 0.841 | 73 / 5 | $10,584 |
| XGBoost, untuned | 0.830 | 0.964 | 0.822 | 79 / 71 | $10,243 |
| **XGBoost (tuned)** | **0.834** | **0.976** | **0.854** | **78 / 20** | $10,495 |

The full table for all ten models is in the README and `results/metrics_test.csv`.

![Precision-recall curves on the test set](../results/figures/05_pr_curves_test.png){width=62%}

**The goal was met.** The tuned XGBoost beats the baseline by 0.136 in PR-AUC. Because 95 frauds is a small sample, I bootstrapped the test set 1,000 times: the 95% interval for the improvement is **+0.07 to +0.21**, so it is real, not luck. The interval for the tuned model's own PR-AUC is 0.76 to 0.90, so I met the 0.80 target on this split, but a different random split could land slightly under it.

**The cutoff matters as much as the model.** At the default 0.5 cutoff the tuned XGBoost catches 69 of 95 frauds with 1 false alarm. At the dollar cutoff picked on validation (0.027) it catches 78 with 20 false alarms. Logistic regression with class weights shows this most clearly: at 0.5 its F1 is 0.09 because it flags thousands of transactions, but with a tuned cutoff its F1 is 0.82.

# 5. What did not work, or did not matter

- **Imbalance fixes helped the tree models only a little.** For XGBoost, no fix (0.830), class weights (0.826), and SMOTE (0.827) are inside each other's noise, and the tuning grid even picked *no* class weighting. For random forest they added about 0.02 (0.800 to 0.817 and 0.823). For logistic regression, SMOTE and class weights did not raise PR-AUC either. Before this project I assumed SMOTE was necessary for imbalanced data. Here, picking the cutoff did the job SMOTE was supposed to do.
- **Better PR-AUC did not buy much more money.** All ten models save between about $10,200 and $11,100 out of $14,766 of test-set fraud. The 17 frauds the best model misses look completely normal to it (median score about 0.0001), and 16 of those 17 are also missed by the baseline. Most of the large frauds (8 of the 12 over $500) are easy and get caught by every model. On dollars alone, logistic regression with SMOTE actually came out on top ($11,070), but with 95 frauds a few hundred dollars is one or two transactions, so I don't read anything into that ranking.
- **The better model's dollar edge holds across review costs, but it stays small.** At a $1 review cost the tuned XGBoost saves about $660 more than the baseline (it can afford to flag more, 156 transactions, and catch a few more frauds); at $25 it saves about $630 more (it flags fewer, 83, and keeps its precision). Against $14,766 of fraud, that is a 4–5 point difference.
- **Validation looked better than test.** The tuned XGBoost scored 0.892 PR-AUC on validation and 0.834 on test. Part of that gap is noise (94 vs 95 frauds), and part is that I chose the model *because* it scored highest on validation, which makes the validation number optimistic. That is exactly why the test set was kept separate.
- **ROC-AUC would have hidden all of this.** Every model scores 0.94–0.98 ROC-AUC, while PR-AUC ranges from 0.68 to 0.83. My proposal's choice of PR-AUC as the main metric was right.

# 6. Limitations

- Two days of data from one European processor in 2013. Fraud patterns change over time, and a random split ignores that. A time-based split (train on day 1, test on day 2) would be a harder and more realistic test.
- V1–V28 are anonymized, so I can say *which* features matter (V14, V10, and V12 lead the XGBoost importance) but not *what* they mean.
- The $5 review cost is my assumption, not real bank data. A missed fraud likely costs more than its amount (chargeback fees, customer trust), which would push the cutoff lower.

# 7. Working with an AI coding agent

I used Claude Code for this project; the full prompt log is in `ai_log/`. What I learned:

- **The agent is fast at the plumbing.** The download script, seeded pipelines, cutoff search, bootstrap, and figures took minutes, not days. That left the time for deciding *what* to test.
- **It fixed its own bugs when the output looked wrong,** but only after running the code. Its first dollar-cutoff search looped over every possible cutoff and would have been far too slow; the quick mode first overwrote the full results; two charts had overlapping labels and a broken dollar sign. Running everything and looking at the output was the step that caught these.
- **Repeatability is a separate job from "it runs on my machine."** The agent found that the newest NumPy no longer installs on Python 3.11, that an XGBoost dependency only exists on Linux, and that Kaggle needs a login. Each would have broken a clean-machine run. Testing from a fresh clone in a fresh environment was the only way to see that.
- **The agent will happily produce an optimistic story; the numbers have to keep it honest.** The bootstrap interval, the validation-vs-test gap, and the flat dollar results are the parts of this report that a quick read of the headline PR-AUC would have missed.
