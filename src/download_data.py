"""Download the Kaggle "Credit Card Fraud Detection" dataset (mlg-ulb) into data/creditcard.csv.

Source 1 (default, no account needed): a public GitHub mirror of the same file kept by
Jason Brownlee (github.com/jbrownlee/Datasets). It is the Kaggle file with the header row removed.

Source 2 (fallback): the Kaggle API. Needs the `kaggle` package and the environment variables
KAGGLE_USERNAME and KAGGLE_KEY. No key is stored in this repository.

Either way, the script checks that the file has 284,807 rows and 492 fraud cases before it
writes data/creditcard.csv, so a wrong or damaged download is caught right away.
"""
import io
import os
import ssl
import subprocess
import sys
import urllib.request
import zipfile

import certifi
import pandas as pd

from config import COLUMNS, DATA_DIR, RAW_CSV, ensure_dirs

MIRROR_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/creditcard.csv.zip"
EXPECTED_ROWS = 284_807
EXPECTED_FRAUD = 492


def check(df: pd.DataFrame) -> None:
    if df.shape != (EXPECTED_ROWS, 31):
        raise ValueError(f"Unexpected shape {df.shape}, expected ({EXPECTED_ROWS}, 31)")
    n_fraud = int(df["Class"].sum())
    if n_fraud != EXPECTED_FRAUD:
        raise ValueError(f"Unexpected fraud count {n_fraud}, expected {EXPECTED_FRAUD}")


def from_mirror() -> pd.DataFrame:
    print(f"Downloading from GitHub mirror:\n  {MIRROR_URL}")
    # Use certifi's certificates: python.org installs on macOS ship without any,
    # which makes HTTPS downloads fail with CERTIFICATE_VERIFY_FAILED.
    ctx = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(MIRROR_URL, timeout=300, context=ctx) as resp:
        blob = resp.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        with z.open("creditcard.csv") as f:
            # The mirror has no header row, so the column names are added here.
            df = pd.read_csv(f, header=None, names=COLUMNS)
    return df


def from_kaggle() -> pd.DataFrame:
    if not (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
        raise RuntimeError("Set KAGGLE_USERNAME and KAGGLE_KEY to use the Kaggle fallback.")
    print("Downloading from Kaggle API (mlg-ulb/creditcardfraud)")
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", "mlg-ulb/creditcardfraud",
         "-p", str(DATA_DIR), "--unzip"],
        check=True,
    )
    return pd.read_csv(DATA_DIR / "creditcard.csv")


def main() -> None:
    ensure_dirs()
    if RAW_CSV.exists():
        df = pd.read_csv(RAW_CSV)
        check(df)
        print(f"Data already present and verified: {RAW_CSV.relative_to(DATA_DIR.parent)}")
        return
    try:
        df = from_mirror()
    except Exception as err:  # network blocked, mirror gone, etc.
        print(f"Mirror failed ({err}). Trying Kaggle API...")
        df = from_kaggle()
    df = df[COLUMNS]
    check(df)
    df.to_csv(RAW_CSV, index=False)
    print(f"Saved {len(df):,} rows ({int(df['Class'].sum())} fraud) to data/creditcard.csv")


if __name__ == "__main__":
    sys.exit(main())
