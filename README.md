# Credit Card Fraud Detection

**Project 2: Data Mining with an AI Coding Agent (NJIT)**

**Team:** Xavier Romero (xr34@njit.edu), individual project
**AI coding agent:** Claude Code (Anthropic)

## The problem

Can a model catch most credit card fraud without flagging a lot of normal purchases?

Only 0.17% of the transactions in this dataset are fraud. A model that answers "not fraud" every time is 99.8% accurate and catches nothing, so accuracy and the default 0.5 cutoff are the wrong tools here. This project uses PR-AUC as the main metric, picks cutoffs on purpose instead of using 0.5, and also measures each model in dollars: fraud money caught minus the cost of reviewing every flagged transaction.

**Goal from the approved proposal (Oct 22):** beat a plain logistic regression baseline on unseen test data, with a target test PR-AUC of **0.80 or higher**.

## Dataset

| | |
|---|---|
| Name | Credit Card Fraud Detection (Machine Learning Group, Université Libre de Bruxelles, with Worldline) |
| Source | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud |
| Size | 284,807 transactions, 31 columns, about 150 MB as CSV; 492 fraud (0.173%) |
| Contents | Two days of European cardholder transactions (September 2013). `Time` (seconds since the first transaction), `Amount` (euros), `V1`–`V28` (anonymized PCA components), `Class` (1 = fraud) |
| License | Open Data Commons Database Contents License (DbCL) v1.0 |
| Citation | Dal Pozzolo, Caelen, Johnson, Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE SSCI, 2015 |

The CSV is **not committed** (it is larger than GitHub's 100 MB file limit). `src/download_data.py` downloads it automatically:

1. **Default, no account needed:** a public GitHub mirror of the same file (`github.com/jbrownlee/Datasets`, `creditcard.csv.zip`). That copy has no header row; the script adds the column names.
2. **Fallback:** the Kaggle API, if the mirror is unreachable. This needs `pip install kaggle` and the environment variables `KAGGLE_USERNAME` and `KAGGLE_KEY`. No key is stored in this repository.

Either way, the script refuses to continue unless the file has exactly 284,807 rows and 492 fraud cases.

## Approach

1. Look at the data to understand class balance, distribution of amounts, time, features that differ for fraud cases. Found 1,081 duplicate rows, no missing values. (`src/eda.py`)
2. Remove duplicate records before splitting the data; apply log transformation on Amount; divide data into 60/20/20 train/validation/test with seed 42. (`src/preprocess.py`)
3. Train models for logistic regression, random forest, XGBoost, with no balance adjustment, with class weight adjustment, and with SMOTE (on training data only), also use XGBoost with hyperparameter tuning (24 settings). (`src/train_evaluate.py`)
4. From the validation set, select the best model, parameters and cutoff. Apply once to test set.
5. Use three cutoff thresholds for each model to optimize for maximum F1, minimum 90% precision, and maximum dollars saved.
6. Fraud case caught = amount of fraud saved; fraud review cost = $5 per flagged transaction (range $1-$25 was also used).
7. There are 95 fraud cases in the test set. For calculating the confidence interval for PR-AUC, use 1,000 bootstrap resamples.

## Results

All numbers are on the **test set** (56,746 transactions, 95 fraud), from `results/metrics_test.csv` and `results/dollars_test.csv`. Random guessing scores a PR-AUC of about 0.002.

| Model | PR-AUC | ROC-AUC | F1 at 0.5 | F1 at tuned cutoff | Recall at 90%-precision cutoff | Net $ saved |
|---|---|---|---|---|---|---|
| **LogReg (baseline)** | 0.698 | 0.949 | 0.700 | 0.787 | 0.589 | $10,236 |
| LogReg + class weights | 0.682 | 0.962 | 0.094 | 0.816 | 0.621 | $10,534 |
| LogReg + SMOTE | 0.698 | 0.956 | 0.526 | 0.771 | 0.589 | $11,070 |
| Random Forest | 0.800 | 0.941 | 0.819 | 0.828 | 0.758 | $10,554 |
| Random Forest + class weights | 0.817 | 0.938 | 0.819 | 0.830 | 0.747 | $10,540 |
| Random Forest + SMOTE | 0.823 | 0.967 | 0.841 | 0.841 | 0.747 | $10,584 |
| XGBoost | 0.830 | 0.964 | 0.824 | 0.822 | 0.789 | $10,243 |
| XGBoost + class weights | 0.826 | 0.971 | 0.843 | 0.850 | 0.789 | $10,536 |
| XGBoost + SMOTE | 0.827 | 0.965 | 0.851 | 0.808 | 0.789 | $10,583 |
| **XGBoost (tuned), best on validation** | **0.834** | **0.976** | 0.836 | **0.854** | **0.800** | $10,495 |

**Headline:**

- Goal was met. Tuned XGBoost had test PR-AUC of 0.834, vs baseline of 0.698, and target of 0.80. The range of improvement was +0.07 to +0.21. The model's PR-AUC on other splits of the data would likely fall in the 0.76 to 0.90 range, meaning we could miss our 0.80 target on some of those splits.
- Out of 56,746 test transactions, at the dollar cutoff the model flagged 98 as fraudulent, and of those 78 were true frauds and 20 were false alarms. With a cutoff of 0.5, only 69 frauds are caught.
- There isn't much difference between the models on actual dollars, as each was able to save between $10,200 and $11,100 of the total $14,766. Frauds that weren't detected by the best model are mostly also missed by the other models.
- Imbalance was not the major driver, as the XGBoost score changed by less than 0.01 and random forest by about 0.02. Class weights reduced Logistic Regression to a 0.09 F1 score at the 0.5 cutoff.
- ROC-AUC scores for each of the models ranged between 0.94 and 0.98, giving the false impression that there isn't much difference in performance of these models, but PR-AUC reveals the true differences.

More detail, figures, and what didn't work are in [`report/report.md`](report/report.md).

### Saved outputs (`results/`)

| File | What it is |
|---|---|
| `eda_summary.json` | Dataset facts (counts, duplicates, amounts, top features) |
| `metrics_test.csv`, `metrics_validation.csv` | Every model, every metric, every cutoff |
| `dollars_test.csv` | Dollar analysis per model, plus "flag nothing" and "flag everything" |
| `cost_sensitivity.csv` | Baseline vs best model at review costs of $1–$25 |
| `xgb_tuning.csv` | The XGBoost grid, scored on validation |
| `bootstrap_ci.csv` | 95% intervals for test PR-AUC |
| `summary.json` | Headline numbers and runtime |
| `models/best_model.joblib` | The tuned XGBoost pipeline (about 0.6 MB) |
| `figures/01`–`10` | EDA plots, PR and ROC curves, model comparison, confusion matrices, dollars vs cutoff, feature importance |
| `quick/` | The same outputs from the quick configuration |

## How to reproduce (from a fresh clone)

**Fastest check, no install:** [open `run_in_colab.ipynb` in Google Colab](https://colab.research.google.com/github/xaviersrome-glitch/credit-card-fraud-detection/blob/main/run_in_colab.ipynb), then choose **Runtime → Run all**. It runs the quick configuration and prints the results table.

**On your own machine:**

**Requirements:** Python **3.12 or 3.13** (NumPy 2.5 does not support 3.11), internet access for the data download, about 1 GB of free disk space. Tested on Linux with Python 3.12.3 and 3.13; the pinned packages have wheels for Windows and macOS too.

```bash
git clone https://github.com/xaviersrome-glitch/credit-card-fraud-detection.git
cd credit-card-fraud-detection

python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows (PowerShell):
#   .venv\Scripts\Activate.ps1

pip install -r requirements.txt

python run_all.py            # full run, about 8-15 minutes
```

**macOS note:** XGBoost needs the OpenMP runtime, which macOS does not include. If you see `XGBoost Library (libxgboost.dylib) could not be loaded`, run `brew install libomp` once and rerun. (Without Homebrew, this works too, in the same terminal: `export DYLD_LIBRARY_PATH=$(python -c "import sklearn, os; print(os.path.join(os.path.dirname(sklearn.__file__), '.dylibs'))")`, which reuses the copy that ships inside scikit-learn.) Windows and Linux need nothing extra.

`run_all.py` is the single entry point. It runs, in order:

1. `src/download_data.py`: downloads and checks `data/creditcard.csv`
2. `src/eda.py`: data understanding, writes `results/eda_summary.json` and figures 01–04
3. `src/train_evaluate.py`: trains, tunes, picks cutoffs, scores the test set, and writes everything else in `results/`

**Quick configuration (about 2-3 minutes):**

```bash
python run_all.py --quick
```

This uses 100 trees instead of 300 and a 2-setting XGBoost grid instead of 24, with the same data split. Its outputs go to `results/quick/`, so they never overwrite the full results. Quick-mode headline: tuned XGBoost test PR-AUC **0.836** vs baseline **0.698**.

**Repeatability notes:**

- Every random step uses seed 42 (`src/config.py`): the splits, SMOTE, random forest, XGBoost, and the bootstrap.
- All paths are relative to the repository folder; nothing points outside it.
- No API keys are needed. The optional Kaggle fallback reads `KAGGLE_USERNAME` and `KAGGLE_KEY` from environment variables.
- On Linux/Windows (x86 CPUs), results should match the tables above to 3 decimal places. Tested on Linux with Python 3.12 and 3.13: identical output files.
- **On Apple Silicon Macs (M1/M2/M3), XGBoost scores differ slightly** because XGBoost's floating-point math differs between ARM and x86 CPUs. Logistic regression and plain random forest match exactly; the XGBoost models differ by up to about 0.01 PR-AUC. The conclusions don't change. Quick-mode results from a MacBook Air (Python 3.12.3):

  | Model (quick mode, test PR-AUC) | Linux x86 | Mac (Apple Silicon) |
  |---|---|---|
  | LogReg (baseline) | 0.6978 | 0.6978 |
  | Random Forest | 0.7932 | 0.7932 |
  | Random Forest + SMOTE | 0.8232 | 0.8237 |
  | XGBoost | 0.8284 | 0.8239 |
  | XGBoost (tuned) | **0.8355** | **0.8308** |

## Repository layout

```
run_all.py               single entry point (add --quick for the short run)
requirements.in          the packages used directly
requirements.txt         fully pinned versions (all platforms)
.python-version          3.13
src/
  config.py              paths, seed, split sizes, dollar assumptions
  download_data.py       gets and verifies the dataset
  preprocess.py          dedup, LogAmount, stratified 60/20/20 split
  eda.py                 data understanding
  train_evaluate.py      models, tuning, cutoffs, dollars, test scoring, figures
  plot_style.py          shared chart style
data/                    creditcard.csv is downloaded here (not committed)
results/                 saved metrics, figures, and the best model
report/                  written report (Markdown and PDF)
ai_log/                  prompts given to Claude Code and notes on what it produced
slides/                  final presentation (.pptx) and the approved proposal
```

## AI coding agent

The code in this repository was written with Claude Code. The prompts, what the agent produced, and what was changed are in [`ai_log/`](ai_log/).
