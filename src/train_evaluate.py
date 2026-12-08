"""Train every model, pick cutoffs on validation, and score once on the test set.

Rules that keep the test score honest:
  * Models are fitted on TRAIN only. Scaling and SMOTE sit inside the pipeline, so they
    only ever see training rows.
  * Hyperparameters, the best model, and every cutoff are chosen on VALIDATION.
  * TEST is used once, at the end, to report numbers.

Outputs (results/)
  metrics_validation.csv    every model on validation
  metrics_test.csv          every model on test (main results table)
  dollars_test.csv          dollar analysis on test for every model + "no model" baselines
  cost_sensitivity.csv      best model's dollar result for different review costs
  xgb_tuning.csv            small XGBoost grid search, scored on validation
  bootstrap_ci.csv          95% bootstrap intervals for test PR-AUC (baseline vs best)
  summary.json              headline numbers used in the README and report
  models/best_model.joblib  the chosen model
  figures/05..10            curves, confusion matrix, dollars, importance
"""
import argparse
import itertools
import json
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import plot_style as ps
from config import (FIG_DIR, MODEL_DIR, PR_AUC_TARGET, PRECISION_TARGET, RESULTS_DIR,
                    REVIEW_COST, REVIEW_COST_SENSITIVITY, SEED, ensure_dirs)
from preprocess import FEATURES, load_splits

# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
SMOTE_RATIO = 0.10  # after SMOTE, fraud = 10% of legit in the training data


def smote():
    return SMOTE(sampling_strategy=SMOTE_RATIO, random_state=SEED)


def xgb(n_estimators=300, max_depth=4, learning_rate=0.1, scale_pos_weight=1.0):
    return XGBClassifier(
        n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=scale_pos_weight,
        tree_method="hist", eval_metric="aucpr", random_state=SEED, n_jobs=2)


def rf(n_estimators, class_weight=None):
    return RandomForestClassifier(
        n_estimators=n_estimators, min_samples_leaf=2, max_features="sqrt",
        class_weight=class_weight, random_state=SEED, n_jobs=-1)


def build_models(quick: bool, pos_weight: float):
    n_trees = 100 if quick else 300
    lr = dict(max_iter=2000, random_state=SEED)
    return {
        # name: (pipeline, family, imbalance fix)
        "LogReg (baseline)": (Pipeline([("scale", StandardScaler()),
                                         ("clf", LogisticRegression(**lr))]), "LogReg", "none"),
        "LogReg + class weights": (Pipeline([("scale", StandardScaler()),
                                             ("clf", LogisticRegression(class_weight="balanced", **lr))]),
                                   "LogReg", "class weights"),
        "LogReg + SMOTE": (Pipeline([("scale", StandardScaler()), ("smote", smote()),
                                     ("clf", LogisticRegression(**lr))]), "LogReg", "SMOTE"),
        "Random Forest": (Pipeline([("clf", rf(n_trees))]), "RandomForest", "none"),
        "Random Forest + class weights": (Pipeline([("clf", rf(n_trees, "balanced_subsample"))]),
                                          "RandomForest", "class weights"),
        "Random Forest + SMOTE": (Pipeline([("smote", smote()), ("clf", rf(n_trees))]),
                                  "RandomForest", "SMOTE"),
        "XGBoost": (Pipeline([("clf", xgb(n_trees))]), "XGBoost", "none"),
        "XGBoost + class weights": (Pipeline([("clf", xgb(n_trees, scale_pos_weight=pos_weight))]),
                                    "XGBoost", "class weights"),
        "XGBoost + SMOTE": (Pipeline([("smote", smote()), ("clf", xgb(n_trees))]),
                            "XGBoost", "SMOTE"),
    }


# --------------------------------------------------------------------------------------
# Metrics and cutoffs
# --------------------------------------------------------------------------------------
def net_dollars(y, p, amount, thr, cost=REVIEW_COST):
    """Money saved by flagging transactions with score >= thr.

    caught fraud saves its amount; every flag (fraud or not) costs one review.
    """
    flag = p >= thr
    tp = flag & (y == 1)
    return float(amount[tp].sum() - cost * flag.sum())


def cutoff_max_dollars(y, p, amount, cost=REVIEW_COST):
    """Cutoff that maximizes net dollars. Flagging nothing ($0) is allowed, so it never loses money."""
    order = np.argsort(-p, kind="stable")
    ps_, gain = p[order], np.where(y[order] == 1, amount[order], 0.0) - cost
    net = np.cumsum(gain)                     # net $ if we flag the top k+1 scores
    last_of_tie = np.r_[ps_[1:] != ps_[:-1], True]  # a cutoff cannot split tied scores
    net = np.where(last_of_tie, net, -np.inf)
    k = int(np.argmax(net))
    if net[k] <= 0:
        return 1.01  # flag nothing
    return float(ps_[k])


def cutoff_max_f1(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[int(np.argmax(f1))])


def cutoff_for_precision(y, p, target=PRECISION_TARGET):
    """Lowest cutoff whose validation precision is >= target (= the most recall at that precision)."""
    prec, rec, thr = precision_recall_curve(y, p)
    ok = np.where(prec[:-1] >= target)[0]
    if len(ok) == 0:
        return float(thr[-1])
    return float(thr[ok[np.argmax(rec[:-1][ok])]])


def scores_at(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def evaluate(name, y, p, amount, cuts):
    row = {"model": name,
           "pr_auc": average_precision_score(y, p),
           "roc_auc": roc_auc_score(y, p)}
    s05 = scores_at(y, p, 0.5)
    row.update({"f1@0.5": s05["f1"], "recall@0.5": s05["recall"], "precision@0.5": s05["precision"]})
    sf = scores_at(y, p, cuts["f1"])
    row.update({"cutoff_f1": cuts["f1"], "f1@tuned": sf["f1"],
                "recall@tuned": sf["recall"], "precision@tuned": sf["precision"]})
    sp = scores_at(y, p, cuts["precision"])
    row.update({"cutoff_p90": cuts["precision"], "recall@p90cut": sp["recall"],
                "precision@p90cut": sp["precision"]})
    sd = scores_at(y, p, cuts["dollars"])
    row.update({"cutoff_dollars": cuts["dollars"],
                "net_dollars": net_dollars(y, p, amount, cuts["dollars"]),
                "flags": sd["tp"] + sd["fp"], "frauds_caught": sd["tp"],
                "false_alarms": sd["fp"], "frauds_missed": sd["fn"]})
    return row


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="fewer trees and a smaller grid (a few minutes)")
    args = ap.parse_args()
    t0 = time.time()
    global RESULTS_DIR, FIG_DIR, MODEL_DIR
    if args.quick:  # keep quick results separate so they never overwrite the full run
        RESULTS_DIR = RESULTS_DIR / "quick"
        FIG_DIR, MODEL_DIR = RESULTS_DIR / "figures", RESULTS_DIR / "models"
        for p in (RESULTS_DIR, FIG_DIR, MODEL_DIR):
            p.mkdir(parents=True, exist_ok=True)
    ensure_dirs()
    ps.apply()
    np.random.seed(SEED)

    d = load_splits()
    tr, va, te = d["train"], d["val"], d["test"]
    pos_weight = float((tr["y"] == 0).sum() / (tr["y"] == 1).sum())
    split_info = {k: {"rows": int(len(v["y"])), "fraud": int(v["y"].sum())} for k, v in d.items()}
    print("Split sizes:", split_info)

    # ---- 1. fit every model on train, score on validation -----------------------------
    models = build_models(args.quick, pos_weight)
    val_probs, fitted, fit_secs = {}, {}, {}
    for name, (pipe, _, _) in models.items():
        s = time.time()
        pipe.fit(tr["X"], tr["y"])
        fit_secs[name] = time.time() - s
        val_probs[name] = pipe.predict_proba(va["X"])[:, 1]
        fitted[name] = pipe
        print(f"  {name:32s} val PR-AUC {average_precision_score(va['y'], val_probs[name]):.4f}"
              f"  ({fit_secs[name]:.0f}s)")

    # ---- 2. small XGBoost grid, scored on validation ---------------------------------
    if args.quick:
        grid = {"max_depth": [4], "learning_rate": [0.1], "n_estimators": [200],
                "scale_pos_weight": [1.0, np.sqrt(pos_weight)]}
    else:
        grid = {"max_depth": [3, 4, 6], "learning_rate": [0.05, 0.1],
                "n_estimators": [300, 600], "scale_pos_weight": [1.0, np.sqrt(pos_weight)]}
    tune_rows = []
    best_cfg, best_ap, best_pipe, best_p = None, -1, None, None
    for md, lr_, ne, spw in itertools.product(*grid.values()):
        pipe = Pipeline([("clf", xgb(ne, md, lr_, spw))])
        pipe.fit(tr["X"], tr["y"])
        p = pipe.predict_proba(va["X"])[:, 1]
        ap_ = average_precision_score(va["y"], p)
        tune_rows.append({"max_depth": md, "learning_rate": lr_, "n_estimators": ne,
                          "scale_pos_weight": round(spw, 2), "val_pr_auc": ap_})
        if ap_ > best_ap:
            best_cfg, best_ap, best_pipe, best_p = (md, lr_, ne, spw), ap_, pipe, p
    pd.DataFrame(tune_rows).sort_values("val_pr_auc", ascending=False).round(4) \
        .to_csv(RESULTS_DIR / "xgb_tuning.csv", index=False)
    tuned_name = "XGBoost (tuned)"
    models[tuned_name] = (best_pipe, "XGBoost", "tuned grid")
    fitted[tuned_name] = best_pipe
    val_probs[tuned_name] = best_p
    print(f"  {tuned_name:32s} val PR-AUC {best_ap:.4f}  config={best_cfg}")

    # ---- 3. pick cutoffs on validation; pick the best model on validation PR-AUC -----
    cuts = {n: {"f1": cutoff_max_f1(va["y"], p),
                "precision": cutoff_for_precision(va["y"], p),
                "dollars": cutoff_max_dollars(va["y"], p, va["amount"])}
            for n, p in val_probs.items()}
    val_rows = [evaluate(n, va["y"], p, va["amount"], cuts[n]) for n, p in val_probs.items()]
    val_df = pd.DataFrame(val_rows)
    best_name = val_df.sort_values("pr_auc", ascending=False).iloc[0]["model"]
    baseline_name = "LogReg (baseline)"
    print(f"Best model on validation: {best_name}")

    # ---- 4. score everything on test, once -------------------------------------------
    test_probs = {n: fitted[n].predict_proba(te["X"])[:, 1] for n in fitted}
    test_rows = []
    for n, p in test_probs.items():
        r = evaluate(n, te["y"], p, te["amount"], cuts[n])
        r["family"], r["imbalance_fix"] = models[n][1], models[n][2]
        test_rows.append(r)
    test_df = pd.DataFrame(test_rows)
    order = list(models)
    test_df["order"] = test_df["model"].map(order.index)
    test_df = test_df.sort_values("order").drop(columns="order")
    val_df.round(4).to_csv(RESULTS_DIR / "metrics_validation.csv", index=False)
    test_df.round(4).to_csv(RESULTS_DIR / "metrics_test.csv", index=False)

    # ---- 5. dollar analysis -----------------------------------------------------------
    fraud_total = float(te["amount"][te["y"] == 1].sum())
    n_all = len(te["y"])
    dollar_rows = [
        {"strategy": "No model (flag nothing)", "flags": 0, "frauds_caught": 0, "false_alarms": 0,
         "fraud_dollars_caught": 0.0, "review_cost": 0.0, "net_dollars": 0.0},
        {"strategy": "Flag everything", "flags": n_all, "frauds_caught": int(te["y"].sum()),
         "false_alarms": int((te["y"] == 0).sum()), "fraud_dollars_caught": fraud_total,
         "review_cost": REVIEW_COST * n_all, "net_dollars": fraud_total - REVIEW_COST * n_all},
    ]
    for n, p in test_probs.items():
        flag = p >= cuts[n]["dollars"]
        caught = float(te["amount"][flag & (te["y"] == 1)].sum())
        dollar_rows.append({
            "strategy": n, "flags": int(flag.sum()),
            "frauds_caught": int((flag & (te["y"] == 1)).sum()),
            "false_alarms": int((flag & (te["y"] == 0)).sum()),
            "fraud_dollars_caught": caught, "review_cost": REVIEW_COST * flag.sum(),
            "net_dollars": caught - REVIEW_COST * flag.sum()})
    dollars_df = pd.DataFrame(dollar_rows)
    dollars_df["share_of_fraud_dollars_caught"] = dollars_df["fraud_dollars_caught"] / fraud_total
    dollars_df.round(4).to_csv(RESULTS_DIR / "dollars_test.csv", index=False)

    sens = []
    for c in REVIEW_COST_SENSITIVITY:
        for n in (baseline_name, best_name):
            t = cutoff_max_dollars(va["y"], val_probs[n], va["amount"], c)
            sens.append({"review_cost": c, "model": n, "cutoff": t,
                         "net_dollars_test": net_dollars(te["y"], test_probs[n], te["amount"], t, c),
                         "flags_test": int((test_probs[n] >= t).sum())})
    sens_df = pd.DataFrame(sens)
    sens_df.round(4).to_csv(RESULTS_DIR / "cost_sensitivity.csv", index=False)

    # ---- 6. bootstrap confidence interval on test PR-AUC -----------------------------
    rng = np.random.default_rng(SEED)
    n_boot = 200 if args.quick else 1000
    boots = {baseline_name: [], best_name: [], "difference": []}
    y = te["y"]
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        a = average_precision_score(y[idx], test_probs[baseline_name][idx])
        b = average_precision_score(y[idx], test_probs[best_name][idx])
        boots[baseline_name].append(a)
        boots[best_name].append(b)
        boots["difference"].append(b - a)
    ci = pd.DataFrame([{"quantity": k, "mean": np.mean(v), "ci_low": np.percentile(v, 2.5),
                        "ci_high": np.percentile(v, 97.5)} for k, v in boots.items()])
    ci.round(4).to_csv(RESULTS_DIR / "bootstrap_ci.csv", index=False)

    # ---- 7. save the best model and a summary ---------------------------------------
    joblib.dump(fitted[best_name], MODEL_DIR / "best_model.joblib")
    best_row = test_df.set_index("model").loc[best_name]
    base_row = test_df.set_index("model").loc[baseline_name]
    summary = {
        "mode": "quick" if args.quick else "full",
        "split": split_info,
        "best_model": best_name,
        "best_xgb_config": dict(zip(grid.keys(), [round(float(v), 3) for v in best_cfg])),
        "baseline_test_pr_auc": round(float(base_row["pr_auc"]), 4),
        "best_test_pr_auc": round(float(best_row["pr_auc"]), 4),
        "pr_auc_target": PR_AUC_TARGET,
        "target_met": bool(best_row["pr_auc"] >= PR_AUC_TARGET),
        "best_beats_baseline": bool(best_row["pr_auc"] > base_row["pr_auc"]),
        "test_fraud_dollars_total": round(fraud_total, 2),
        "best_net_dollars_test": round(float(best_row["net_dollars"]), 2),
        "baseline_net_dollars_test": round(float(base_row["net_dollars"]), 2),
        "review_cost_assumed": REVIEW_COST,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(RESULTS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # ---- 8. figures -----------------------------------------------------------------
    make_figures(te, test_probs, cuts, best_name, baseline_name, test_df, dollars_df,
                 sens_df, fitted[best_name])
    print(json.dumps(summary, indent=2))
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(test_df[["model", "pr_auc", "roc_auc", "f1@0.5", "f1@tuned", "recall@p90cut",
                       "precision@p90cut", "net_dollars"]].round(4).to_string(index=False))


def best_of_family(test_df, family):
    sub = test_df[test_df["family"] == family]
    return sub.sort_values("pr_auc", ascending=False).iloc[0]["model"]


def make_figures(te, test_probs, cuts, best_name, baseline_name, test_df, dollars_df,
                 sens_df, best_pipe):
    y = te["y"]
    # Four lines max: the baseline plus the best of each family.
    shown = [baseline_name]
    for fam in ("LogReg", "RandomForest", "XGBoost"):
        m = best_of_family(test_df, fam)
        if m not in shown:
            shown.append(m)
    colors = {m: ps.SERIES[i] for i, m in enumerate(shown)}

    # 5. PR curves
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for m in shown:
        prec, rec, _ = precision_recall_curve(y, test_probs[m])
        ax.plot(rec, prec, color=colors[m],
                label=f"{m} (PR-AUC {average_precision_score(y, test_probs[m]):.3f})")
    ax.axhline(y.mean(), color=ps.TEXT_2, linestyle=":", linewidth=1)
    ax.text(0.98, y.mean() + 0.02, f"random guessing ({y.mean():.4f})", color=ps.TEXT_2, fontsize=8, ha="right")
    ax.set_xlabel("Recall (share of fraud caught)")
    ax.set_ylabel("Precision (share of flags that are fraud)")
    ax.set_title("Precision-recall curves on the test set")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left", fontsize=8)
    fig.savefig(FIG_DIR / "05_pr_curves_test.png")
    plt.close(fig)

    # 6. ROC curves
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for m in shown:
        fpr, tpr, _ = roc_curve(y, test_probs[m])
        ax.plot(fpr, tpr, color=colors[m], label=f"{m} (ROC-AUC {roc_auc_score(y, test_probs[m]):.3f})")
    ax.plot([0, 1], [0, 1], color=ps.TEXT_2, linestyle=":", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves look great for every model (that's the trap)")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(FIG_DIR / "06_roc_curves_test.png")
    plt.close(fig)

    # 7. Model comparison bar chart (PR-AUC, all models)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    df = test_df.iloc[::-1]
    fam_color = {"LogReg": ps.SERIES[0], "RandomForest": ps.SERIES[1], "XGBoost": ps.SERIES[2]}
    ax.barh(df["model"], df["pr_auc"], color=[fam_color[f] for f in df["family"]], height=0.6)
    for i, v in enumerate(df["pr_auc"]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8, color=ps.TEXT)
    ax.axvline(PR_AUC_TARGET, color=ps.TEXT_2, linestyle="--", linewidth=1)
    ax.text(PR_AUC_TARGET + 0.005, len(df) - 0.4, "target 0.80", color=ps.TEXT_2, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_title("Every model, test PR-AUC")
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in fam_color.values()]
    ax.legend(handles, ["Logistic regression", "Random forest", "XGBoost"], loc="upper center",
              bbox_to_anchor=(0.4, -0.13), ncol=3, fontsize=8)
    fig.savefig(FIG_DIR / "07_model_comparison_pr_auc.png")
    plt.close(fig)

    # 8. Confusion matrices: best model at 0.5 vs at the dollar cutoff
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, (label, thr) in zip(axes, [("default cutoff 0.5", 0.5),
                                       (f"dollar cutoff {cuts[best_name]['dollars']:.3f}",
                                        cuts[best_name]["dollars"])]):
        cm = confusion_matrix(y, (test_probs[best_name] >= thr).astype(int), labels=[0, 1])
        ax.imshow(np.log1p(cm), cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}", ha="center", va="center",
                    color="white" if np.log1p(v) > np.log1p(cm).max() / 2 else ps.TEXT, fontsize=11)
        ax.set_xticks([0, 1], ["Pred legit", "Pred fraud"])
        ax.set_yticks([0, 1], ["Actual legit", "Actual fraud"])
        ax.set_title(label, fontsize=10)
        ax.grid(False)
    fig.suptitle(f"{best_name}: test confusion matrices", fontweight="bold", y=1.04)
    fig.savefig(FIG_DIR / "08_confusion_matrix_best.png")
    plt.close(fig)

    # 9. Net dollars vs cutoff (best model and baseline) on test
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    thr_grid = np.linspace(0.001, 0.999, 400)
    for m in (baseline_name, best_name):
        vals = [net_dollars(y, test_probs[m], te["amount"], t) for t in thr_grid]
        ax.plot(thr_grid, vals, color=colors.get(m, ps.SERIES[3]), label=m)
        t = cuts[m]["dollars"]
        ax.plot([t], [net_dollars(y, test_probs[m], te["amount"], t)], "o", markersize=8,
                color=colors.get(m, ps.SERIES[3]), markeredgecolor="white", markeredgewidth=2)
    ax.axhline(0, color=ps.TEXT_2, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Cutoff (log scale); dot = cutoff picked on validation")
    ax.set_ylabel(f"Net \\$ saved on test (review = \\${REVIEW_COST:.0f})")
    ax.set_title("Dollars saved depend on the cutoff")
    ax.legend(fontsize=8)
    fig.savefig(FIG_DIR / "09_net_dollars_vs_cutoff.png")
    plt.close(fig)

    # 10. Feature importance (if tree model)
    clf = best_pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        imp = pd.Series(clf.feature_importances_, index=FEATURES).sort_values().tail(12)
        fig, ax = plt.subplots(figsize=(6.5, 4.6))
        ax.barh(imp.index, imp.values, color=ps.SERIES[0], height=0.6)
        ax.set_xlabel("Importance (gain share)")
        ax.set_title(f"Top features: {best_name}")
        ax.grid(axis="y", visible=False)
        fig.savefig(FIG_DIR / "10_feature_importance_best.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
