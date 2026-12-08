# AI-agent log

**Agent:** Claude (Anthropic, model Claude Opus 5.5), running as a coding agent in the Claude app. The agent works in a Linux workspace with a shell, file editing, and Python, using the same agent tooling as Claude Code.

**How I used it:** I gave the agent the assignment text and my approved proposal deck, made the project decisions, and had it write the code, run it, and draft the documents. Every result in this repository came from code the agent wrote and then ran.

The prompts are in [`prompts.md`](prompts.md), copied as I sent them.

## Session 1: proposal (October 22, 2026)

**What I asked:** help choosing a Project 2 topic, then a 7-slide proposal deck answering the professor's four questions, with speaker notes and phone-readable notes.

**What the agent produced:** four topic options (credit card fraud, the default P2P lending project, stock direction, NBA outcomes) with pros and cons; then the deck in `slides/Romero_Project2_Proposal.pptx`.

**What I decided / changed:**
- Picked credit card fraud over the other options because it fits my FinTech major and cybersecurity background.
- Chose to do it solo, with Claude Code as the agent.
- Asked for simpler, first-person wording on the slides; the agent's first version used terms like SHAP and Isolation Forest and a second "stretch" dataset, which I cut.
- Kept PR-AUC as the main metric, the 0.80 target, and the dollar analysis.

## Session 2: final project (December 8, 2026)

**What I asked:** build the full final submission from the assignment requirements and my approved proposal: code, results, README, report, this log, and final slides. When the agent asked how to handle the written parts, I told it to do everything.

**What the agent produced, in order:**
1. A data download script. Kaggle and OpenML were blocked from the agent's workspace, so it found a public GitHub mirror of the same file, checked that it matches Kaggle's published counts (284,807 rows, 492 fraud), and kept the Kaggle API as a fallback that reads keys from environment variables.
2. EDA (`src/eda.py`), which found 1,081 duplicate rows. The agent decided to drop them before splitting to avoid train/test leakage.
3. Preprocessing and a 60/20/20 split. The proposal only said "train and test"; the agent added a validation set so cutoffs and the best model could be picked without touching test.
4. Ten models (logistic regression, random forest, XGBoost, each with no fix / class weights / SMOTE, plus tuned XGBoost), cutoff selection, the dollar analysis, a cost sensitivity table, and bootstrap confidence intervals.
5. `run_all.py` with a `--quick` mode, pinned requirements, a fresh-clone test in a clean Python 3.12 environment, and these documents.

**Problems found and fixed during the session** (all fixed by the agent after running the code and looking at the output):

| Problem | Fix |
|---|---|
| First dollar-cutoff search tried every distinct score one by one (tens of thousands of passes over the data), far too slow | Rewrote it as one sort plus a running total |
| `--quick` wrote into `results/` and would overwrite the full results | Quick mode now writes to `results/quick/` |
| Model comparison chart legend sat on top of the bars; the "$" in an axis label was read as a math symbol; a chart title overlapped its subtitle | Moved the legend, escaped the "$", moved the title |
| Pinned NumPy 2.5 does not install on Python 3.11 | README now requires Python 3.12+; tested on 3.12 and 3.13 |
| Pinned lock file pulled an XGBoost GPU dependency that only exists on Linux, which would break `pip install` on Windows/macOS | Re-locked with platform markers |
| Draft report said "V14, V4, V10" were the top model features, and that the better model always wins on dollars by raising fewer false alarms | Checked against the saved model and the cost table; corrected to V14, V10, V12, and to what the cost table actually shows |

**What I kept:** everything in the repository as committed.

**What I changed by hand:** nothing in the code. My role was choosing the project, the metrics, and the success target in the proposal, and directing scope in this session.

**Rewriting the written parts:** the agent's drafts of the README and report did not count as my own words, so I rewrote the README's Approach and Headline sections and report sections 2-7 myself. When I sent them back, the agent corrected a few places where my wording changed what a number meant (for example, "the model is within 0.76 to 0.90 of the real value" became "the model's own PR-AUC range is 0.76 to 0.90," and a claim that all models caught the same large frauds was narrowed to the two models that were actually checked).

## What I learned about working with an AI coding agent

See section 7 of [`report/report.md`](../report/report.md).
