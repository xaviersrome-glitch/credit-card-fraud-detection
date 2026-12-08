"""Shared settings for the whole project.

Every path is relative to the repository root, and every random step uses SEED,
so the same code gives the same numbers on any machine.
"""
from pathlib import Path

# Repository root = the folder that contains this "src" folder.
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "creditcard.csv"

RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
MODEL_DIR = RESULTS_DIR / "models"

SEED = 42

# Split: 60% train, 20% validation (for tuning and picking the cutoff), 20% test (touched once).
TEST_SIZE = 0.20
VAL_SIZE = 0.20  # share of the full data

# Dollar analysis assumptions (see README "Dollar analysis").
# Every flagged transaction is reviewed by an analyst; one review costs REVIEW_COST dollars.
# A caught fraud saves its transaction Amount; a missed fraud loses it.
REVIEW_COST = 5.0
REVIEW_COST_SENSITIVITY = [1.0, 2.5, 5.0, 10.0, 25.0]

# Operational target: recall when at least this share of flags are real fraud.
PRECISION_TARGET = 0.90

# Proposal target for the primary metric.
PR_AUC_TARGET = 0.80

COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]


def ensure_dirs():
    for d in (DATA_DIR, RESULTS_DIR, FIG_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
