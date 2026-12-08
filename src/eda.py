"""Data understanding: summary numbers and figures saved to results/.

Outputs
  results/eda_summary.json
  results/figures/01_class_balance.png
  results/figures/02_amount_by_class.png
  results/figures/03_time_by_class.png
  results/figures/04_feature_separation.png
"""
import json

import numpy as np
import matplotlib.pyplot as plt

import plot_style as ps
from config import FIG_DIR, RESULTS_DIR, ensure_dirs
from preprocess import load_raw


def main():
    ensure_dirs()
    ps.apply()
    df = load_raw()
    fraud = df[df["Class"] == 1]
    legit = df[df["Class"] == 0]
    n_dup = int(df.duplicated().sum())
    dedup = df.drop_duplicates()

    # Which features separate fraud from legit the most? Standardized mean difference.
    feats = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]
    smd = {}
    for c in feats:
        pooled = np.sqrt((fraud[c].var() + legit[c].var()) / 2)
        smd[c] = float((fraud[c].mean() - legit[c].mean()) / pooled)
    top = sorted(smd, key=lambda c: abs(smd[c]), reverse=True)

    summary = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "fraud": int(len(fraud)),
        "legit": int(len(legit)),
        "fraud_rate_pct": round(100 * len(fraud) / len(df), 4),
        "missing_values": int(df.isna().sum().sum()),
        "exact_duplicate_rows": n_dup,
        "rows_after_dedup": int(len(dedup)),
        "fraud_after_dedup": int(dedup["Class"].sum()),
        "time_span_hours": round(float(df["Time"].max()) / 3600, 1),
        "amount_median_legit": round(float(legit["Amount"].median()), 2),
        "amount_median_fraud": round(float(fraud["Amount"].median()), 2),
        "amount_mean_legit": round(float(legit["Amount"].mean()), 2),
        "amount_mean_fraud": round(float(fraud["Amount"].mean()), 2),
        "amount_max": round(float(df["Amount"].max()), 2),
        "total_fraud_dollars": round(float(fraud["Amount"].sum()), 2),
        "top5_separating_features": {c: round(smd[c], 2) for c in top[:5]},
    }
    with open(RESULTS_DIR / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    # 1. Class balance (log scale so the fraud bar is visible at all)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    counts = [len(legit), len(fraud)]
    bars = ax.bar(["Legitimate", "Fraud"], counts, color=[ps.LEGIT_COLOR, ps.FRAUD_COLOR], width=0.55)
    ax.set_yscale("log")
    ax.set_ylabel("Transactions (log scale)")
    ax.set_title("Only 0.17% of transactions are fraud")
    for b, n in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, n * 1.25, f"{n:,}", ha="center", color=ps.TEXT)
    ax.set_ylim(1, 2e6)
    ax.grid(axis="x", visible=False)
    fig.savefig(FIG_DIR / "01_class_balance.png")
    plt.close(fig)

    # 2. Amount by class
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    bins = np.linspace(0, np.log1p(df["Amount"].max()), 50)
    ax.hist(np.log1p(legit["Amount"]), bins=bins, density=True, alpha=0.6,
            color=ps.LEGIT_COLOR, label="Legitimate")
    ax.hist(np.log1p(fraud["Amount"]), bins=bins, density=True, alpha=0.6,
            color=ps.FRAUD_COLOR, label="Fraud")
    ticks = [0, 1, 10, 100, 1000, 10000]
    ax.set_xticks(np.log1p(ticks), [f"\\${t:,}" for t in ticks])
    ax.set_xlabel("Transaction amount (log scale)")
    ax.set_ylabel("Density")
    ax.set_title("Fraud amounts are spread wide; many are under $1")
    ax.legend()
    fig.savefig(FIG_DIR / "02_amount_by_class.png")
    plt.close(fig)

    # 3. Time of transaction (hours since start of the 2-day window)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    bins = np.arange(0, 49, 1)
    ax.hist(legit["Time"] / 3600, bins=bins, density=True, alpha=0.6,
            color=ps.LEGIT_COLOR, label="Legitimate")
    ax.hist(fraud["Time"] / 3600, bins=bins, density=True, alpha=0.6,
            color=ps.FRAUD_COLOR, label="Fraud")
    ax.set_xlabel("Hours since first transaction")
    ax.set_ylabel("Density")
    ax.set_title("Legit purchases follow a day/night cycle; fraud is flatter")
    ax.legend()
    fig.savefig(FIG_DIR / "03_time_by_class.png")
    plt.close(fig)

    # 4. Feature separation
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    show = top[:12][::-1]
    vals = [smd[c] for c in show]
    ax.barh(show, vals, color=ps.SERIES[0], height=0.6)
    ax.axvline(0, color=ps.TEXT_2, linewidth=0.8)
    ax.set_xlabel("Fraud mean minus legit mean (in standard deviations)")
    ax.set_title("Features that separate fraud from legit most")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG_DIR / "04_feature_separation.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
