"""Load, clean, and split the data.

Steps (all decided by looking at the data in eda.py):
1. Drop exact duplicate rows (1,081 of them). If a duplicate landed in both train and test,
   the test score would be inflated, so they go before the split.
2. Add a log-scaled Amount: Amount is heavily skewed (most purchases are small, a few are huge).
3. Stratified split into train / validation / test (60 / 20 / 20) with a fixed seed, so each
   part keeps the same 0.17% fraud rate.

Scaling (StandardScaler) is NOT done here. It lives inside each model pipeline and is fitted on
the training data only, so no information from validation or test leaks into training.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import RAW_CSV, SEED, TEST_SIZE, VAL_SIZE

FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["LogAmount"]


def load_raw() -> pd.DataFrame:
    if not RAW_CSV.exists():
        raise FileNotFoundError("data/creditcard.csv not found. Run: python src/download_data.py")
    return pd.read_csv(RAW_CSV)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates().reset_index(drop=True)
    df["LogAmount"] = np.log1p(df["Amount"])
    return df


def split(df: pd.DataFrame):
    """Return dict with X/y/amount for train, val, test."""
    train_val, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df["Class"], random_state=SEED)
    val_share = VAL_SIZE / (1 - TEST_SIZE)  # 0.25 of the remaining 80% = 20% of all
    train, val = train_test_split(
        train_val, test_size=val_share, stratify=train_val["Class"], random_state=SEED)
    parts = {}
    for name, part in (("train", train), ("val", val), ("test", test)):
        parts[name] = {
            "X": part[FEATURES].to_numpy(),
            "y": part["Class"].to_numpy(),
            "amount": part["Amount"].to_numpy(),  # raw dollars, used for the dollar analysis
        }
    return parts


def load_splits():
    return split(clean(load_raw()))
